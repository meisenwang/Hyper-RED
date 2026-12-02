"""Prepare 11-class DSEC-Semantic images from centered 50 ms windows in raw left-camera coordinates."""

import argparse
from pathlib import Path

import numpy as np

from HperRED.paths import DOWNSTREAM_DATA_ROOT
from tools.preprocess.event_representation import RepresentationConfig, make_event_image
from tools.preprocess.image_io import write_rgb
from tools.preprocess.pretrain.dsec import DsecEventReader


SEQUENCES = {
    "train": (
        "zurich_city_00_a", "zurich_city_01_a", "zurich_city_02_a", "zurich_city_04_a",
        "zurich_city_05_a", "zurich_city_06_a", "zurich_city_07_a", "zurich_city_08_a",
    ),
    "test": ("zurich_city_13_a", "zurich_city_14_c", "zurich_city_15_a"),
}
PARAMS = RepresentationConfig(sensor_h=440, sensor_w=640)
WINDOW_US = 50_000


def convert_sequence(label_dir, events_h5, event_dir):
    masks = sorted((label_dir / "11classes").glob("*.png"))
    timestamps = np.loadtxt(
        label_dir / f"{label_dir.name}_semantic_timestamps.txt", dtype=np.int64, ndmin=1,
    )
    if not masks or len(masks) != len(timestamps):
        raise ValueError(f"{label_dir}: found {len(masks)} masks and {len(timestamps)} timestamps")
    pos = np.zeros((PARAMS.sensor_h, PARAMS.sensor_w), dtype=np.float32)
    neg = np.zeros_like(pos)
    with DsecEventReader(events_h5) as reader:
        for mask, timestamp in zip(masks, timestamps):
            start = int(timestamp) - WINDOW_US // 2
            x, y, polarity, t, t0, t1 = reader.load_interval(start, start + WINDOW_US)
            rgb, pos, neg, _ = make_event_image(
                x, y, polarity, t, t0, t1, WINDOW_US, pos, neg, PARAMS,
            )
            write_rgb(event_dir / mask.name, rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=DOWNSTREAM_DATA_ROOT / "dsec-seg",
        help="Dataset directory containing labels, train and test",
    )
    args = parser.parse_args()
    for split, sequences in SEQUENCES.items():
        for name in sequences:
            print(f"Preparing {split}/{name}", flush=True)
            convert_sequence(
                args.root / "labels" / split / name,
                args.root / split / name / "events" / "left" / "events.h5",
                args.root / "event_repr_center50" / split / name,
            )


if __name__ == "__main__":
    main()
