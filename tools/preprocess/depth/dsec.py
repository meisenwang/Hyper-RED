"""Generate rectified DSEC event images at the left disparity timestamps."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h5py
import numpy as np

from HperRED.paths import DOWNSTREAM_DATA_ROOT
from tools.preprocess.depth.common import split_pairs
from tools.preprocess.event_representation import RepresentationConfig, make_event_image
from tools.preprocess.image_io import write_rgb
from tools.preprocess.pretrain.common import initial_state
from tools.preprocess.pretrain.dsec import DsecEventReader


def prepare_sequence(item, *, raw_root, label_root, output_root):
    sequence, pairs = item
    root = label_root / sequence
    calibration = root / "calibration" / "cam_to_cam.yaml"
    if not calibration.is_file():
        raise FileNotFoundError(calibration)
    label_files = sorted((root / "disparity" / "event").glob("*.png"))
    timestamps = np.loadtxt(root / "disparity" / "timestamps.txt", dtype=np.int64, ndmin=1)
    expected_files = [label.name for _, label in pairs]
    if (
        [label.name for label in label_files] != expected_files
        or timestamps.shape != (len(pairs),)
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError(f"{sequence}: disparity PNGs, timestamps and released split do not align")

    config = RepresentationConfig()
    shape = (config.sensor_h, config.sensor_w)
    left = raw_root / sequence / "events" / "left"
    with h5py.File(left / "rectify_map.h5", "r") as maps:
        rectify_map = np.asarray(maps["rectify_map"], dtype=np.float32)
    if rectify_map.shape != (*shape, 2):
        raise ValueError(f"{sequence}: unexpected rectification map shape {rectify_map.shape}")
    positive, negative = initial_state(config)
    previous = None
    with DsecEventReader(left / "events.h5") as reader:
        for timestamp, (output, _) in zip(timestamps, pairs):
            if previous is not None and timestamp - previous > 150_000:
                positive.fill(0)
                negative.fill(0)
            x, y, p, t, start, end = reader.load_interval(int(timestamp) - 50_000, int(timestamp))
            valid = (x >= 0) & (x < config.sensor_w) & (y >= 0) & (y < config.sensor_h)
            x_rect, y_rect = np.rint(rectify_map[y[valid], x[valid]]).astype(np.int32).T
            rgb, positive, negative, _ = make_event_image(
                x_rect, y_rect, p[valid], t[valid], start, end, end - start, positive, negative, config
            )
            write_rgb(output_root / output, rgb)
            previous = timestamp
    return sequence, len(pairs)


def main():
    groups = defaultdict(list)
    for event, label in split_pairs("dsec", ("train", "validation")):
        groups[label.parts[0]].append((event, label))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DOWNSTREAM_DATA_ROOT / "dsec-seg" / "train")
    parser.add_argument("--label-root", type=Path, default=DOWNSTREAM_DATA_ROOT / "dsec-depth")
    parser.add_argument("--output-root", type=Path, default=DOWNSTREAM_DATA_ROOT / "dsec-depth-rectified")
    parser.add_argument("--sequence", choices=sorted(groups), nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    prepare = partial(
        prepare_sequence, raw_root=args.raw_root, label_root=args.label_root, output_root=args.output_root
    )
    jobs = [(seq, groups[seq]) for seq in dict.fromkeys(args.sequence or groups)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for sequence, count in pool.map(prepare, jobs):
            print(f"{sequence}: {count} event images", flush=True)


if __name__ == "__main__":
    main()
