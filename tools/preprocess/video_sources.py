"""Discover the RGB clips and frame intervals used for v2e pretraining."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path

import cv2


@dataclass
class Clip:
    name: str
    cache_path: Path
    frames: tuple[Path, ...]
    frame_ids: Sequence[int]
    fps: float
    width: int
    height: int
    video: Path | None = None


def image_size(path):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(f"Cannot decode {path}")
    height, width = image.shape[:2]
    return width, height


def mean_fps(timestamps):
    duration = int(timestamps[-1]) - int(timestamps[0])
    if duration <= 0:
        raise ValueError("Clip timestamps must increase")
    return (len(timestamps) - 1) / (duration / 1e9)


def cityscapes(root):
    for split in ("train", "val", "test"):
        directory = root / "leftImg8bit_sequence" / split
        paths = sorted(directory.glob("*/*_leftImg8bit.png"))
        for prefix, entries in groupby(paths, lambda p: p.name.rsplit("_", 2)[0]):
            indexed = [(int(p.name.rsplit("_", 2)[1]), p) for p in entries]
            for _, run in groupby(enumerate(indexed), lambda item: item[1][0] - item[0]):
                consecutive = [item for _, item in run]
                for i in range(0, len(consecutive) - 29, 30):
                    indices, frames = zip(*consecutive[i:i + 30])
                    city = frames[0].parent.name
                    ts_dir = root / "timestamp_sequence" / split / city
                    stamps = [int((ts_dir / f"{prefix}_{n:06d}_timestamp.txt").read_text().strip())
                              for n in indices]
                    name = f"{split}__{prefix}__start_{indices[0]:06d}"
                    yield Clip(name, Path(split, name), frames, indices, mean_fps(stamps), 2048, 1024)


def dsec(root):
    for split in ("train", "test"):
        paths = sorted((root / split).glob("*_*.png"))
        for name, entries in groupby(paths, lambda p: p.stem.rsplit("_", 1)[0]):
            indexed = sorted((int(p.stem.rsplit("_", 1)[1]), p) for p in entries
                             if p.stem.rsplit("_", 1)[1].isdigit())
            if len(indexed) >= 2:
                indices, frames = zip(*indexed)
                yield Clip(name, Path(split, name), frames, indices, 20.0, 640, 480)


def decd(root):
    for video in sorted(root.glob("*.mp4")):
        reader = cv2.VideoCapture(str(video))
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = reader.get(cv2.CAP_PROP_FPS)
        reader.release()
        if count < 2 or fps <= 0:
            raise ValueError(f"Invalid video metadata for {video}")
        yield Clip(video.stem, Path(video.stem), (), range(count), fps, 1920, 1080, video)


def starts(n):
    # Include the last frame of a clip at the start of the next clip.
    return range(0, n - 1, 299)


def gopro(root):
    for directory in sorted(p for p in root.glob("*/*") if p.is_dir()):
        frames = tuple(sorted(p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}))
        if len(frames) < 2:
            continue
        width, height = image_size(frames[0])
        for i in starts(len(frames)):
            name = f"{directory.parent.name}__{directory.name}__start_{i:06d}"
            yield Clip(name, Path(name), frames[i:i+300], range(i, min(i+300, len(frames))), 240.0, width, height)


def kitti_timestamp(line):
    date, time = line.split()
    hms, _, fraction = time.partition(".")
    epoch = datetime.strptime(f"{date} {hms}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return int(epoch.timestamp()) * 10**9 + int(fraction.ljust(9, "0")[:9])


def kitti(root):
    for directory in sorted(root.glob("*/*_sync/image_02/data")):
        timestamps = [kitti_timestamp(line) for line in (directory.parent / "timestamps.txt").read_text().splitlines() if line.strip()]
        frames = tuple(sorted(directory.glob("*.png")))[:len(timestamps)]
        if len(frames) < 2:
            continue
        width, height = image_size(frames[0])
        drive = directory.parents[1]
        for i in starts(len(frames)):
            window = frames[i:i+300]
            name = f"{drive.parent.name}__{drive.name}__start_{i:010d}"
            yield Clip(name, Path(name), window, range(i, i+len(window)),
                       mean_fps(timestamps[i:i+len(window)]), width, height)


SOURCES = {
    "Cityscapes_v2e_noslomo": cityscapes,
    "DECD_v2e_noslomo": decd,
    "DSEC_v2e_noslomo": dsec,
    "DSEC_v2e_slomo": dsec,
    "GoPro_v2e_noslomo": gopro,
    "KITTI_image02_v2e_noslomo": kitti,
}
