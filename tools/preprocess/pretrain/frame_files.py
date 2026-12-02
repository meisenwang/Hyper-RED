import pickle
import re

import cv2
import numpy as np

from ..event_representation import make_event_image, render_states, update_events
from .common import decay_gap, initial_state


def sorted_events(x, y, p, t):
    if np.any(t[1:] < t[:-1]):
        order = np.argsort(t, kind="stable")
        return x[order], y[order], p[order], t[order]
    return x, y, p, t


def load_ddd17(path):
    with path.open("rb") as handle:
        t, x, y, p = np.asarray(pickle.load(handle))
    return sorted_events(x.astype(np.int32), y.astype(np.int32), p, t.astype(np.int64))


def sensor_events(arrays, config):
    x, y, p, t = arrays
    keep = (x >= 0) & (x < config.sensor_w) & (y >= 0) & (y < config.sensor_h)
    return x[keep], y[keep], p[keep], t[keep]


def ddd17(source, writer, config, *, min_events=500, reset_gap_us=100_000):
    for index in sorted(source.glob("rec*.txt")):
        pairs = []
        for sample_id in dict.fromkeys(index.read_text().splitlines()):
            image = source / "aps_images" / index.stem / f"{sample_id}.png"
            path = source / "dvs_events" / index.stem / f"{sample_id}.pkl"
            if path.is_file() and image.is_file():
                *_, t = load_ddd17(path)
                if t.size:
                    pairs.append((int(t[0]), int(t[-1]) + 1, image, path))

        state = initial_state(config)
        previous = None
        for start, end, image, path in sorted(pairs):
            if previous is not None and start > previous:
                state = decay_gap(state, start - previous, reset_gap_us, config)
            x, y, p, t = sensor_events(load_ddd17(path), config)
            if not t.size:
                continue
            t0, t1 = int(t[0]), int(t[-1]) + 1
            rgb, pos, neg, count = make_event_image(x, y, p, t, t0, t1, t1 - t0, *state, config)
            state = pos, neg
            previous = end
            if count >= min_events:
                writer.write(image.name, image, rgb)


def highrev(source, writer, config, *, segments=11):
    for split in ("train", "val"):
        for image in sorted((source / split / "sharp").glob("*.png")):
            if image.name in writer.names:
                continue
            directory = source / split / "event"
            by_index = {int(p.stem.rsplit("_", 1)[1]): p for p in directory.glob(f"{image.stem}_*.npz")}
            if sorted(by_index) != list(range(segments)):
                continue
            bgr = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.shape[:2] != (config.sensor_h, config.sensor_w):
                continue
            state = initial_state(config)
            previous = None
            for i in range(segments):
                with np.load(by_index[i], allow_pickle=False) as data:
                    # HighREV stores x along image height and y along image width.
                    x = data["y"].ravel().astype(np.int32)
                    y = data["x"].ravel().astype(np.int32)
                    p = data["polarity"].ravel()
                    t = data["timestamp"].ravel().astype(np.int64)
                x, y, p, t = sensor_events(sorted_events(x, y, p, t), config)
                if not t.size:
                    break
                t0, t1 = int(t[0]), int(t[-1]) + 1
                if previous is not None and t0 > previous:
                    state = decay_gap(state, t0 - previous, None, config)
                pos, neg, _ = update_events(x, y, p, t, t0, t1, t1 - t0, *state, config)
                state = pos, neg
                previous = max(previous, t1) if previous is not None else t1
            else:
                writer.write(image.name, image, render_states(*state, config))


def davis(source, writer, config, *, min_events=1000):
    pattern = re.compile(r".+-frame(\d+)-timestamp(\d+(?:\.\d+)?)")
    for events in sorted(source.glob("*/event_ori")):
        sequence = events.parent
        pairs = []
        for path in events.glob("*.npy"):
            image = sequence / "rgb_image" / (path.stem + ".bmp")
            match = pattern.fullmatch(path.stem)
            if match and image.is_file():
                pairs.append((int(match[1]), float(match[2]), path, image))
        state = initial_state(config)
        for frame, stamp, path, image in sorted(pairs):
            rows = np.load(path, allow_pickle=False)
            rows = rows[np.isfinite(rows[:, :4]).all(axis=1)]
            t = np.rint(rows[:, 0].astype(np.float64) * 1e6).astype(np.int64)
            x = np.rint(rows[:, 1]).astype(np.int32)
            y = np.rint(rows[:, 2]).astype(np.int32)
            x, y, p, t = sorted_events(x, y, rows[:, 3], t)
            t0 = int(t[0]) if t.size else round(stamp * 1e6)
            t1 = int(t[-1]) + 1 if t.size else t0 + 1
            rgb, pos, neg, count = make_event_image(x, y, p, t, t0, t1, t1 - t0, *state, config)
            state = pos, neg
            if count >= min_events:
                bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[:2] != (config.sensor_h, config.sensor_w):
                    continue
                writer.write(f"{sequence.name}__frame_{frame:06d}__timestamp_{stamp:.6f}.png", bgr, rgb)
