"""Render the predefined Paired N-Caltech101 splits as classification JPEGs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from HperRED.paths import DOWNSTREAM_DATA_ROOT
from tools.preprocess.event_representation import (
    RepresentationConfig, accumulate_counts, render_states, update_counts,
)
from tools.preprocess.image_io import write_rgb


SPLIT_DIR = "split_train_0.5_val_0.25_test_0.25_new"
TEMPORAL_BINS = 5
RESET_GAP_US = 100_000
PARAMS = RepresentationConfig(
    sensor_h=180, sensor_w=240, c_event=0.4, recent_gamma=1.2, recent_floor=0.12,
    inhibit_beta=0.15, luma_gain=1.1, color_strength=0.14, gamma=0.85, dominance_boost=0.2,
    luma_dtype=np.float64,
)
JPEG_PARAMS = (cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_OPTIMIZE, 1)


def sample_paths(source, output, split):
    event_root = source / "N-Caltech101"
    class_names = {directory.name for directory in event_root.iterdir() if directory.is_dir()}
    split_file = source / SPLIT_DIR / f"{split}.txt"
    classes = yaml.safe_load(split_file.read_text(encoding="utf-8"))
    if set(classes) != class_names:
        raise ValueError(f"{split_file}: split classes differ from the event directories")
    for name, ids in classes.items():
        for sample_id in ids:
            stem = f"{sample_id:04d}"
            yield (
                event_root / name / f"cam0_events_{stem}.npy",
                output / split / name / f"{name}_{stem}.JPEG",
            )


def convert_sample(paths):
    source, destination = paths
    events = np.load(source, allow_pickle=False)
    x = np.rint(events[:, 0]).astype(np.int32)
    y = np.rint(events[:, 1]).astype(np.int32)
    t = np.rint(events[:, 2].astype(np.float64) * 1_000_000).astype(np.int64)
    polarity = events[:, 3]
    valid = (x >= 0) & (x < PARAMS.sensor_w) & (y >= 0) & (y < PARAMS.sensor_h)
    x, y, t, polarity = x[valid], y[valid], t[valid], polarity[valid]
    if not t.size:
        raise ValueError(f"{source}: no events in the sensor field of view")
    if np.any(t[1:] < t[:-1]):
        order = np.argsort(t, kind="stable")
        x, y, t, polarity = x[order], y[order], t[order], polarity[order]

    # A long gap resets both states. Only the segment after the last reset contributes.
    gaps = np.flatnonzero(np.diff(t) >= RESET_GAP_US)
    start = int(gaps[-1]) + 1 if gaps.size else 0
    edges = np.linspace(t[start], int(t[-1]) + 1, num=TEMPORAL_BINS + 1, dtype=np.int64)
    pos = np.zeros((PARAMS.sensor_h, PARAMS.sensor_w), dtype=np.float32)
    neg = np.zeros_like(pos)
    for left, right in zip(edges[:-1], edges[1:]):
        left, right = int(left), max(int(right), int(left) + 1)
        first, last = t.searchsorted([left, right])
        span = slice(first, last)
        counts = accumulate_counts(
            x[span], y[span], polarity[span], t[span], left, right, PARAMS.sensor_h,
            PARAMS.sensor_w, PARAMS.recent_gamma, PARAMS.recent_floor,
        )
        pos, neg = update_counts(pos, neg, *counts, right - left, PARAMS)
    write_rgb(destination, render_states(pos, neg, PARAMS), JPEG_PARAMS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=DOWNSTREAM_DATA_ROOT / "n-caltech101" / "Paired_N-Caltech101",
    )
    parser.add_argument("--output", type=Path, default=DOWNSTREAM_DATA_ROOT / "n-caltech101-cls")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ("train", "val", "test"):
            samples = list(sample_paths(args.source, args.output, split))
            print(f"Preparing {len(samples)} {split} samples", flush=True)
            for _ in pool.map(convert_sample, samples, chunksize=16):
                pass


if __name__ == "__main__":
    main()
