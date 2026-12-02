"""Convert timestamped polarity events to three-channel Hyper-RED images."""

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class RepresentationConfig:
    sensor_w: int = 640
    sensor_h: int = 480
    c_event: float = 0.45
    k0: float = 7e-6
    decay_b: float = 2.0
    alpha: float = 1.0
    kmin: float = 2e-6
    kmax: float = 1.5e-5
    kernel: int = 5
    activity_tau: float = 4.0
    state_cap: float = 8.0
    recent_gamma: float = 3.0
    recent_floor: float = 0.04
    inhibit_beta: float = 0.30
    luma_gain: float = 1.0
    sum_scale: float = 9.0
    color_strength: float = 0.15
    gamma: float = 0.92
    dominance_boost: float = 0.35
    luma_dtype: type = np.float32


def box_filter(img: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return img.astype(np.float32, copy=False)
    return cv2.blur(img.astype(np.float32, copy=False), (ksize, ksize), borderType=cv2.BORDER_REPLICATE)


def smooth_positive_saturate(x: np.ndarray, vmax: float) -> np.ndarray:
    vmax = max(float(vmax), 1e-6)
    return vmax * np.tanh(x / vmax)


def accumulate_counts(
    xs: np.ndarray,
    ys: np.ndarray,
    ps: np.ndarray,
    ts: np.ndarray,
    t0: int,
    t1: int,
    h: int,
    w: int,
    recent_gamma: float,
    recent_floor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    pos = np.zeros((h, w), dtype=np.float32)
    neg = np.zeros((h, w), dtype=np.float32)
    if len(xs) == 0:
        return pos, neg

    duration = max(float(t1 - t0), 1.0)
    recency = (ts.astype(np.float32) - float(t0)) / duration
    recency = np.clip(recency, 0.0, 1.0)
    weights = recent_floor + (1.0 - recent_floor) * np.power(recency, recent_gamma)

    pos_mask = ps > 0
    neg_mask = ~pos_mask

    flat_pos = ys[pos_mask] * w + xs[pos_mask]
    flat_neg = ys[neg_mask] * w + xs[neg_mask]

    if flat_pos.size > 0:
        pos += np.bincount(flat_pos, weights=weights[pos_mask], minlength=h * w).reshape(h, w).astype(np.float32)
    if flat_neg.size > 0:
        neg += np.bincount(flat_neg, weights=weights[neg_mask], minlength=h * w).reshape(h, w).astype(np.float32)
    return pos, neg


def adaptive_update(
    state_pos: np.ndarray,
    state_neg: np.ndarray,
    pos: np.ndarray,
    neg: np.ndarray,
    dt_us: int,
    c_event: float,
    k0: float,
    decay_b: float,
    alpha: float,
    kmin: float,
    kmax: float,
    activity_tau: float,
    kernel: int,
    state_cap: float,
    inhibit_beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    signed = pos - neg
    total = pos + neg

    act_local = box_filter(total, kernel)
    signed_local = box_filter(signed, kernel)

    act_norm = act_local / (act_local + max(activity_tau, 1e-6))
    consistency = np.abs(signed_local) / (act_local + 1e-6)
    reliability = np.clip(act_norm * consistency, 0.0, 1.0)

    k_eff = np.clip(k0 * (1.0 + alpha * (1.0 - reliability)), kmin, kmax)
    base = np.clip(1.0 - k_eff * float(dt_us), 1e-6, 1.0)
    decay = np.power(base, decay_b)

    decayed_pos = state_pos * decay
    decayed_neg = state_neg * decay

    raw_pos = decayed_pos + c_event * pos
    raw_neg = decayed_neg + c_event * neg

    if inhibit_beta > 0:
        comp_pos = np.maximum(raw_pos - inhibit_beta * raw_neg, 0.0)
        comp_neg = np.maximum(raw_neg - inhibit_beta * raw_pos, 0.0)
    else:
        comp_pos = raw_pos
        comp_neg = raw_neg

    new_pos = smooth_positive_saturate(comp_pos, vmax=state_cap)
    new_neg = smooth_positive_saturate(comp_neg, vmax=state_cap)
    return new_pos, new_neg


def pseudo_rgb_from_states(
    state_pos: np.ndarray,
    state_neg: np.ndarray,
    luma_gain: float,
    sum_scale: float,
    color_strength: float,
    gamma: float,
    dominance_boost: float,
    luma_dtype=np.float32,
) -> np.ndarray:
    dominant = np.maximum(state_pos, state_neg)
    total = state_pos + state_neg
    contrast = np.abs(state_pos - state_neg)

    structure = np.clip((1.0 - dominance_boost) * dominant + dominance_boost * contrast, 0.0, None)
    denom = max(np.log1p(luma_gain * max(sum_scale, 1e-6)), 1e-6)
    lum = np.log1p(luma_gain * structure).astype(luma_dtype, copy=False) / luma_dtype(denom)
    lum = np.clip(lum, 0.0, 1.0)

    pol = (state_pos - state_neg) / (total + 1e-6)
    pol = np.clip(pol, -1.0, 1.0)
    pos_bias = np.clip(pol, 0.0, 1.0)
    neg_bias = np.clip(-pol, 0.0, 1.0)

    r = np.clip(lum + color_strength * pos_bias, 0.0, 1.0)
    g = lum
    b = np.clip(lum + color_strength * neg_bias, 0.0, 1.0)

    if gamma is not None and gamma > 0 and abs(gamma - 1.0) > 1e-6:
        r = np.power(r, gamma)
        g = np.power(g, gamma)
        b = np.power(b, gamma)

    rgb = np.stack([r, g, b], axis=-1)
    rgb = (255.0 * rgb).round().astype(np.uint8)
    return rgb


def update_counts(state_pos, state_neg, pos, neg, dt_us, args):
    return adaptive_update(
        state_pos=state_pos,
        state_neg=state_neg,
        pos=pos,
        neg=neg,
        dt_us=dt_us,
        c_event=args.c_event,
        k0=args.k0,
        decay_b=args.decay_b,
        alpha=args.alpha,
        kmin=args.kmin,
        kmax=args.kmax,
        activity_tau=args.activity_tau,
        kernel=args.kernel,
        state_cap=args.state_cap,
        inhibit_beta=args.inhibit_beta,
    )



def render_states(state_pos, state_neg, args):
    return pseudo_rgb_from_states(
        state_pos=state_pos,
        state_neg=state_neg,
        luma_gain=args.luma_gain,
        sum_scale=args.sum_scale,
        color_strength=args.color_strength,
        gamma=args.gamma,
        dominance_boost=args.dominance_boost,
        luma_dtype=args.luma_dtype,
    )


def update_events(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    t: np.ndarray,
    rel_t0: int,
    rel_t1: int,
    dt_us: int,
    state_pos: np.ndarray,
    state_neg: np.ndarray,
    args,
) -> Tuple[np.ndarray, np.ndarray, int]:
    valid = (x >= 0) & (x < args.sensor_w) & (y >= 0) & (y < args.sensor_h)
    x, y, p, t = x[valid], y[valid], p[valid], t[valid]
    valid_event_count = int(len(t))

    pos, neg = accumulate_counts(
        x, y, p, t,
        rel_t0, rel_t1,
        args.sensor_h, args.sensor_w,
        recent_gamma=args.recent_gamma,
        recent_floor=args.recent_floor,
    )

    state_pos, state_neg = update_counts(state_pos, state_neg, pos, neg, dt_us, args)
    return state_pos, state_neg, valid_event_count


def make_event_image(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    t: np.ndarray,
    rel_t0: int,
    rel_t1: int,
    dt_us: int,
    state_pos: np.ndarray,
    state_neg: np.ndarray,
    args,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    pos, neg, count = update_events(x, y, p, t, rel_t0, rel_t1, dt_us, state_pos, state_neg, args)
    return render_states(pos, neg, args), pos, neg, count
