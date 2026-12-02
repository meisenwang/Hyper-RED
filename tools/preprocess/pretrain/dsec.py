from pathlib import Path
from typing import Tuple

import h5py
import hdf5plugin  # noqa: F401 (registers DSEC HDF5 compression filters)
import numpy as np

from ..event_representation import make_event_image
from .common import initial_state


class DsecEventReader:
    def __init__(self, h5_path: Path):
        self.f = h5py.File(h5_path, "r")
        events = self.f["events"]
        self.x = events["x"]
        self.y = events["y"]
        self.p = events["p"]
        self.t = events["t"]
        self.ms_to_idx = np.asarray(self.f["ms_to_idx"], dtype=np.int64)
        self.t_offset = int(self.f["t_offset"][()])
        self.n_events = int(self.t.shape[0])

    def close(self):
        self.f.close()

    def __enter__(self) -> "DsecEventReader":
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _ms_index(self, ms: int) -> int:
        if ms <= 0:
            return 0
        if ms >= len(self.ms_to_idx):
            return self.n_events
        return int(self.ms_to_idx[ms])

    def _rough_bounds(self, rel_t0: int, rel_t1: int) -> Tuple[int, int]:
        if rel_t1 <= 0 or self.n_events == 0:
            return 0, 0

        start_ms = max(rel_t0 // 1000 - 1, 0)
        end_ms = max(rel_t1 // 1000 + 2, 0)
        idx0 = self._ms_index(int(start_ms))
        idx1 = self._ms_index(int(end_ms))
        idx0 = max(0, min(idx0, self.n_events))
        idx1 = max(idx0, min(idx1, self.n_events))
        return idx0, idx1

    def load_interval(self, abs_t0: int, abs_t1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        rel_t0 = int(abs_t0) - self.t_offset
        rel_t1 = int(abs_t1) - self.t_offset
        rough0, rough1 = self._rough_bounds(rel_t0, rel_t1)
        times = np.asarray(self.t[rough0:rough1], dtype=np.int64)
        lo = rough0 + int(np.searchsorted(times, rel_t0, side="left"))
        hi = rough0 + int(np.searchsorted(times, rel_t1, side="left"))
        xs = np.asarray(self.x[lo:hi], dtype=np.int32)
        ys = np.asarray(self.y[lo:hi], dtype=np.int32)
        ps = np.where(np.asarray(self.p[lo:hi]) > 0, 1, -1).astype(np.int8)
        ts = np.asarray(self.t[lo:hi], dtype=np.int64)
        return xs, ys, ps, ts, rel_t0, rel_t1


def convert(source, writer, config, *, window_us=50_000, min_events=1000):
    for sequence in sorted(source.iterdir()):
        stamps = sequence / "images/timestamps.txt"
        if not stamps.is_file():
            continue
        events = sequence / "events/left/events.h5"
        frames = sequence / "images/left/distorted"
        if not events.is_file() or not frames.is_dir():
            continue
        timestamps = np.loadtxt(stamps, dtype=np.int64, ndmin=1)
        state = initial_state(config)
        with DsecEventReader(events) as reader:
            for i, (start, end) in enumerate(zip(timestamps, timestamps[1:])):
                image = frames / f"{i:06d}.png"
                if not image.is_file() or end <= start:
                    continue
                x, y, p, t, t0, t1 = reader.load_interval(start, end)
                rgb, pos, neg, count = make_event_image(x, y, p, t, t0, t1, window_us, *state, config)
                state = pos, neg
                if count >= min_events:
                    writer.write(f"{sequence.name}__frame_{i:06d}.png", image, rgb)
