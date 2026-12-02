import re

import numpy as np

from ..event_representation import render_states, update_events
from .common import decay_gap, initial_state
from .frame_files import sorted_events


def component(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")


def convert(source, writer, config, selected, *, reset_gap_us=100_000):
    groups = {name.rsplit("__", 1)[0] for name in selected}
    for directory in sorted(source.glob("*/*/frame_event")):
        group = f"{component(directory.parent.parent.name)}__{component(directory.parent.name)}"
        if group not in groups:
            continue
        events, images = {}, {}
        for path in sorted(directory.glob("*.npy")):
            match = re.fullmatch(r"(\d+)_(\d+)", path.stem)
            if match:
                events.setdefault(int(match[1]), (path, int(match[2])))
        for image in sorted(directory.glob("*.png")):
            match = re.fullmatch(r"(\d+)_\d+_\d+_(\d+)_(\d+)", image.stem)
            if match and int(match[3]) > int(match[2]):
                images.setdefault(int(match[1]), (image, int(match[3])))
        state = initial_state(config)
        previous = None
        for t0 in sorted(events.keys() & images.keys()):
            path, event_end = events[t0]
            image, exposure_end = images[t0]
            t1 = event_end if event_end > t0 else exposure_end
            if previous is not None and t0 > previous:
                state = decay_gap(state, t0 - previous, reset_gap_us, config)
            rows = np.load(path, allow_pickle=False)
            t = rows[:, 0].astype(np.int64)
            keep = (t >= t0) & (t < t1)
            x = rows[keep, 1].astype(np.int32)
            y = rows[keep, 2].astype(np.int32)
            x, y, p, t = sorted_events(x, y, rows[keep, 3], t[keep])
            pos, neg, _ = update_events(x, y, p, t, t0, t1, t1 - t0, *state, config)
            state = pos, neg
            previous = max(previous, t1) if previous is not None else t1
            name = f"{group}__{t0}.png"
            if name in selected:
                writer.write(name, image, render_states(*state, config))
