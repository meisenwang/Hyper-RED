"""Simulate or replay v2e events and write the paired pretraining images."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import h5py
import numpy as np

from HperRED.paths import PRETRAIN_DATA_ROOT, REPO_ROOT
from .event_representation import RepresentationConfig, make_event_image
from .output import staged_output
from .video_sources import SOURCES


def simulate(dataset, clip, directory, args):
    source = clip.video
    if source is None:
        source = directory / "frames"
        source.mkdir()
        for i, frame in enumerate(clip.frames):
            (source / f"{i:010d}{frame.suffix.lower()}").symlink_to(frame.resolve())
    output = directory / "simulated"
    gopro = dataset == "GoPro_v2e_noslomo"
    cmd = [
        str(args.v2e_python), "v2e.py", "-i", str(source),
        "--input_frame_rate", f"{clip.fps:.12f}", "--output_folder", str(output),
        "--overwrite", "--no_preview", "--skip_video_output",
        "--output_width", str(clip.width), "--output_height", str(clip.height),
        "--pos_thres", str(0.35 if gopro else 0.15), "--neg_thres", str(0.35 if gopro else 0.15),
        "--sigma_thres", str(0.015 if gopro else 0.03),
        "--refractory_period", str(0.0012 if gopro else 0.0005),
        "--cutoff_hz", str(0 if dataset == "DSEC_v2e_noslomo" else 15),
        "--dvs_h5", "events.h5", "--dvs_emulator_seed", "0",
    ]
    if dataset.startswith("DSEC"):
        cmd.extend(["--batch_size", "8"])
    elif dataset.startswith("Cityscapes"):
        cmd.extend(["--batch_size", "1"])
    if dataset == "DSEC_v2e_slomo":
        model = args.v2e_dir / "input" / "SuperSloMo39.ckpt"
        if not model.is_file():
            raise FileNotFoundError(model)
        cmd.extend(["--slomo_model", str(model.resolve()), "--timestamp_resolution", "0.001",
                    "--auto_timestamp_resolution", "False"])
    else:
        cmd.append("--disable_slomo")
    subprocess.run(cmd, cwd=args.v2e_dir, check=True)
    return output / "events.h5"


class EventWindows:
    """Read increasing, half-open frame intervals in the v2e HDF5 stream."""

    def __init__(self, events):
        if events.ndim != 2 or events.shape[1] != 4:
            raise ValueError(f"Expected v2e rows [t_us,x,y,p], got {events.shape}")
        self.events = events
        self.next_index = 0
        self.buffer = np.empty((0, 4), dtype=events.dtype)

    def read(self, t0, t1):
        pieces = []
        while True:
            if not len(self.buffer):
                if self.next_index == len(self.events):
                    break
                self.buffer = self.events[self.next_index:self.next_index + 524288]
                self.next_index += len(self.buffer)
            times = self.buffer[:, 0]
            start, end = np.searchsorted(times, [t0, t1], side="left")
            if end > start:
                pieces.append(self.buffer[start:end])
            self.buffer = self.buffer[end:]
            if len(self.buffer):
                break
        if not pieces:
            return np.empty((0, 4), dtype=self.events.dtype)
        return np.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def keep_gopro(rgb, x, y, count, config):
    if not 2000 <= count <= 100000:
        return False
    valid = (x >= 0) & (x < config.sensor_w) & (y >= 0) & (y < config.sensor_h)
    pixels = y[valid].astype(np.int64) * config.sensor_w + x[valid]
    _, counts = np.unique(pixels, return_counts=True)
    area = config.sensor_h * config.sensor_w
    raw_coverage = len(counts) / area
    image = rgb.astype(np.float32)
    coverage = np.count_nonzero(image.sum(axis=2) > 0) / area
    saturation = np.count_nonzero(image.max(axis=2) >= 250) / area
    return (0.0005 <= raw_coverage <= 0.25 and counts.max() / count <= 0.08
            and image.std() >= 1.0 and image.mean() <= 140.0
            and 0.001 <= coverage <= 0.65 and saturation <= 0.08)


def render(dataset, clip, h5_path, output, manifest):
    gopro = dataset == "GoPro_v2e_noslomo"
    config = RepresentationConfig(sensor_w=clip.width, sensor_h=clip.height)
    if gopro:
        config = replace(config, luma_gain=2.0, sum_scale=5.0, color_strength=0.18, gamma=0.75)
    pos = np.zeros((clip.height, clip.width), dtype=np.float32)
    neg = np.zeros_like(pos)
    period = 1e6 / clip.fps
    written = 0
    with ExitStack() as stack:
        events = stack.enter_context(h5py.File(h5_path, "r"))["events"]
        stream = EventWindows(events)
        if not len(events):
            return 0
        last_time = int(events[-1, 0])
        if clip.video:
            cap = cv2.VideoCapture(str(clip.video))
            stack.callback(cap.release)
        for i, frame_id in enumerate(clip.frame_ids[:-1]):
            t0, t1 = round(i * period), round((i + 1) * period)
            if t0 >= last_time:
                break
            if clip.video:
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {i} of {clip.video}")
                if frame.shape[:2] != pos.shape:
                    continue
            if gopro and i % 14 == 0:
                pos.fill(0)
                neg.fill(0)
            rows = stream.read(t0, t1)
            x, y = rows[:, 1].astype(np.int32), rows[:, 2].astype(np.int32)
            p = np.where(rows[:, 3] > 0, 1, -1).astype(np.int8)
            rgb, pos, neg, count = make_event_image(
                x, y, p, rows[:, 0].astype(np.int64), t0, t1, t1-t0, pos, neg, config)
            if gopro:
                if i % 14 < 4 or not keep_gopro(rgb, x, y, count, config):
                    continue
                name = f"{clip.name}__pos_{frame_id:06d}__frame_{clip.frames[i].stem}.png"
            else:
                if count < 1000:
                    continue
                digits = 10 if dataset.startswith("KITTI") else 6
                name = f"{clip.name}__frame_{frame_id:0{digits}d}.png"
            if clip.video:
                if not cv2.imwrite(str(output / "images" / name), frame):
                    raise OSError(f"Cannot write RGB frame {name}")
            else:
                shutil.copyfile(clip.frames[i], output / "images" / name)
            if not cv2.imwrite(str(output / "events" / name), rgb[..., ::-1]):
                raise OSError(f"Cannot write event frame {name}")
            manifest.write(json.dumps(dict(image_file=f"images/{name}", event_file=f"events/{name}",
                                           t0_us=t0, t1_us=t1, valid_event_count=count)) + "\n")
            written += 1
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing the original RGB input")
    parser.add_argument("--output", type=Path, help="Default: data/pretrain-processed/<dataset>")
    parser.add_argument("--v2e-dir", type=Path, default=REPO_ROOT / "v2e", help="v2e checkout")
    parser.add_argument("--v2e-python", type=Path, default=sys.executable, help="Python from the v2e environment")
    parser.add_argument("--events-root", type=Path, help="Replay existing <clip>/events.h5 files instead of simulating")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if not args.events_root and not (args.v2e_dir / "v2e.py").is_file():
        parser.error("supply the v2e checkout with --v2e-dir, or existing streams with --events-root")
    output = (args.output or PRETRAIN_DATA_ROOT / args.dataset).resolve()
    with staged_output(output) as result:
        (result / "images").mkdir()
        (result / "events").mkdir()
        total = 0
        with (result / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for clip in SOURCES[args.dataset](source):
                if args.events_root:
                    path = args.events_root / clip.cache_path / "events.h5"
                    total += render(args.dataset, clip, path, result, manifest)
                else:
                    with tempfile.TemporaryDirectory(dir=result.parent) as scratch:
                        path = simulate(args.dataset, clip, Path(scratch), args)
                        total += render(args.dataset, clip, path, result, manifest)
        if not total:
            raise RuntimeError(f"No usable pairs from {source}")
    print(f"{args.dataset}: {total} image-event pairs in {output}")


if __name__ == "__main__":
    main()
