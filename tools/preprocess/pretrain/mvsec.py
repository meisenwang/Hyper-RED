import h5py
import numpy as np

from ..event_representation import render_states, update_events
from .common import initial_state


def convert(source, writer, config, selected, *, reset_gap_us=100_000):
    for path in sorted(source.glob("*/*_data.hdf5")):
        sequence = path.stem.removesuffix("_data")
        state = initial_state(config)
        with h5py.File(path, "r") as handle:
            camera = handle["davis/left"]
            stamps = np.asarray(camera["image_raw_ts"]).reshape(-1)
            indices = np.asarray(camera["image_raw_event_inds"]).reshape(-1)
            events = camera["events"]
            for i in range(1, len(stamps)):
                t0, t1 = float(stamps[i - 1]), float(stamps[i])
                if t1 <= t0:
                    continue
                dt = max(round((t1 - t0) * 1e6), 1)
                if dt >= reset_gap_us:
                    state = initial_state(config)
                lo = max(int(indices[i - 1]) + 1, 0)
                hi = max(int(indices[i]) + 1, 0)
                rows = np.asarray(events[lo:hi])
                ts = rows[:, 2].astype(np.float64)
                keep = (ts >= t0) & (ts < t1)
                rows = rows[keep]
                t = np.clip(np.floor((ts[keep] - t0) * 1e6).astype(np.int64), 0, dt - 1)
                x, y, p = rows[:, 0].astype(np.int32), rows[:, 1].astype(np.int32), rows[:, 3]
                pos, neg, _ = update_events(x, y, p, t, 0, dt, dt, *state, config)
                state = pos, neg
                name = f"{sequence}__frame_{i:06d}.png"
                if name in selected:
                    image = np.asarray(camera["image_raw"][i], dtype=np.uint8)
                    if image.ndim == 3 and image.shape[-1] == 3:
                        image = image[..., ::-1]
                    writer.write(name, image, render_states(*state, config))
