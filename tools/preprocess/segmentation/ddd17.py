"""Prepare six-class DDD17-Seg event images from causal 50 ms windows at native mask resolution."""

import argparse
from pathlib import Path

import numpy as np

from HperRED.paths import DOWNSTREAM_DATA_ROOT
from tools.preprocess.event_representation import RepresentationConfig, make_event_image
from tools.preprocess.image_io import write_bytes, write_rgb


SCENES = {"train": ("dir0", "dir3", "dir4", "dir6", "dir7"), "test": ("dir1",)}
PARAMS = RepresentationConfig(
    sensor_h=200, sensor_w=346, c_event=1.0, k0=5e-6, kmin=1e-6, kmax=1.2e-5,
    recent_gamma=2.2, recent_floor=0.08, sum_scale=4.0, color_strength=0.20, gamma=0.75,
)
WINDOW_US = 50_000


def convert_scene(scene, event_dir, label_dir):
    masks = sorted((scene / "segmentation_masks").glob("segmentation_*.png"))
    if not masks:
        raise FileNotFoundError(f"No segmentation masks under {scene}")
    index = np.load(scene / "index" / "index_50ms.npy", allow_pickle=False)
    timestamps = np.memmap(scene / "events.dat.t", mode="r", dtype=np.int64)
    coords = np.memmap(scene / "events.dat.xyp", mode="r", dtype=np.int16).reshape(-1, 3)
    if len(coords) != len(timestamps):
        raise ValueError(f"{scene}: event timestamp and coordinate counts differ")
    pos = np.zeros((PARAMS.sensor_h, PARAMS.sensor_w), dtype=np.float32)
    neg = np.zeros_like(pos)
    for mask in masks:
        frame_id = int(mask.stem.removeprefix("segmentation_"))
        if not 1 <= frame_id <= len(index):
            raise ValueError(f"Invalid frame ID {frame_id} for {scene}")
        time_ns, end, start = map(int, index[frame_id - 1])
        if not 0 <= start <= end <= len(coords):
            raise ValueError(f"Invalid event interval {start}:{end} for {mask.name}")
        x, y, polarity = coords[start:end].astype(np.int32).T
        rgb, pos, neg, _ = make_event_image(
            x, y, polarity, timestamps[start:end],
            time_ns - WINDOW_US * 1000, time_ns, WINDOW_US, pos, neg, PARAMS,
        )
        write_rgb(event_dir / mask.name, rgb)
        write_bytes(label_dir / mask.name, mask.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=DOWNSTREAM_DATA_ROOT / "ddd17-seg",
        help="Dataset directory containing ddd17_seg/data",
    )
    args = parser.parse_args()
    for split, scenes in SCENES.items():
        for name in scenes:
            print(f"Preparing {split}/{name}", flush=True)
            convert_scene(
                args.root / "ddd17_seg" / "data" / name,
                args.root / "event_repr_causal50_labelnative" / split / name,
                args.root / "labels_6classes" / split / name,
            )


if __name__ == "__main__":
    main()
