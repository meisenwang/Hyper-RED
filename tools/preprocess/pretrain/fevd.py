from typing import Tuple

import numpy as np

from ..event_representation import render_states, update_counts
from .common import initial_state
from .frame_files import sorted_events


def accumulate_counts_bilinear(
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
    time_weights = recent_floor + (1.0 - recent_floor) * np.power(recency, recent_gamma)

    x0 = np.floor(xs).astype(np.int32, copy=False)
    y0 = np.floor(ys).astype(np.int32, copy=False)
    dx = xs.astype(np.float32, copy=False) - x0.astype(np.float32)
    dy = ys.astype(np.float32, copy=False) - y0.astype(np.float32)

    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    w00 = (1.0 - dx) * (1.0 - dy)
    w10 = dx * (1.0 - dy)
    w01 = (1.0 - dx) * dy
    w11 = dx * dy

    pos_mask = ps > 0
    neg_mask = ~pos_mask

    def add_splat(out: np.ndarray, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        for xx, yy, spatial_w in (
            (x0, y0, w00),
            (x1, y0, w10),
            (x0, y1, w01),
            (x1, y1, w11),
        ):
            flat = yy[mask] * w + xx[mask]
            weights = time_weights[mask] * spatial_w[mask]
            out += np.bincount(flat, weights=weights, minlength=h * w).reshape(h, w).astype(np.float32)

    add_splat(pos, pos_mask)
    add_splat(neg, neg_mask)
    return pos, neg


def convert(source, writer, config, selected):
    for scene in sorted({name.rsplit("__", 1)[0] for name in selected}):
        directory = source / scene
        state = initial_state(config)
        for path in sorted((directory / "warped_events").glob("*.npz")):
            image = directory / "gt_down_corrected" / (path.stem + ".png")
            if not image.is_file():
                continue
            with np.load(path, allow_pickle=False) as data:
                x, y, p, t = (data[k].ravel() for k in ("x", "y", "p", "t"))
            t = t.astype(np.int64)
            t0, t1 = int(t.min()), int(t.max()) + 1
            keep = (x >= 0) & (x < config.sensor_w) & (y >= 0) & (y < config.sensor_h)
            x, y, p, t = sorted_events(x[keep].astype(np.float32), y[keep].astype(np.float32), p[keep], t[keep])
            counts = accumulate_counts_bilinear(
                x, y, p, t, t0, t1, config.sensor_h, config.sensor_w, config.recent_gamma, config.recent_floor,
            )
            state = update_counts(*state, *counts, t1 - t0, config)
            name = f"{scene}__{image.name}"
            if name in selected:
                writer.write(name, image, render_states(*state, config))
