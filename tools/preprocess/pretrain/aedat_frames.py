import re
from collections import defaultdict

import aedat
import numpy as np

from ..event_representation import render_states, update_events
from .common import initial_state


def aligned_windows(path, intervals):
    packets = (pkt["events"] for pkt in aedat.Decoder(path) if "events" in pkt and len(pkt["events"]))
    packet = next(packets, None)
    for t0, t1, name, image in intervals:
        if t1 <= t0:
            continue
        parts = []
        while packet is not None and packet["t"][0] < t1:
            stamps = packet["t"]
            lo, hi = np.searchsorted(stamps, (t0, t1))
            if hi > lo:
                parts.append(packet[lo:hi])
            if stamps[-1] >= t1:
                break
            packet = next(packets, None)
        if parts:
            rows = np.concatenate(parts)
            x, y = rows["x"].astype(np.int32), rows["y"].astype(np.int32)
            p, t = rows["on"], rows["t"].astype(np.int64) - t0
        else:
            x, y = np.empty(0, np.int32), np.empty(0, np.int32)
            p, t = np.empty(0, bool), np.empty(0, np.int64)
        yield x, y, p, t, t1 - t0, name, image


def convert(source, writer, config, dataset, selected, *, first_window_us=50_000):
    groups = defaultdict(set)
    for name in selected:
        subset, sequence, frame = name.split("__", 2)
        groups[(subset, sequence)].add(frame)
    recurrent = dataset == "COESOT"
    for (subset, sequence), names in sorted(groups.items()):
        directory = source / subset / sequence
        path = directory / (sequence + ".aedat4")
        if not recurrent and not path.is_file():
            path = sorted(directory.glob("*.aedat4"))[0]
        stamps = [int(pkt["frame"]["t"]) for pkt in aedat.Decoder(path) if "frame" in pkt]
        image_dir = directory / (f"{sequence}_aps" if recurrent else "vis_imgs")
        images = {}
        for image in sorted(image_dir.iterdir()):
            match = re.fullmatch(r"frame(\d+)", image.stem)
            if match and image.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                images.setdefault(int(match[1]), image)
        intervals = []
        for pos, (frame, image) in enumerate(sorted(images.items())):
            # COESOT pairs the nth exported APS frame with the nth frame packet.
            index = pos if recurrent else frame
            frame_name = image.stem + image.suffix.lower()
            keep = frame_name in names
            if index >= len(stamps) or (not recurrent and not keep):
                continue
            t1 = stamps[index]
            t0 = stamps[index - 1] if index else max(t1 - first_window_us, 0)
            intervals.append((t0, t1, frame_name, image))

        state = zero = initial_state(config)
        for x, y, p, t, dt, frame_name, image in aligned_windows(path, intervals):
            pos, neg, _ = update_events(x, y, p, t, 0, dt, dt, *(state if recurrent else zero), config)
            state = pos, neg
            if frame_name in names:
                writer.write(f"{subset}__{sequence}__{frame_name}", image, render_states(*state, config))
