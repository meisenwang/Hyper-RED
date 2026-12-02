"""Generate the MVSEC event/depth pairs listed in the released train and test splits."""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

from HperRED.paths import DOWNSTREAM_DATA_ROOT
from tools.preprocess.depth.common import split_pairs
from tools.preprocess.event_representation import make_event_image
from tools.preprocess.image_io import write_image, write_rgb
from tools.preprocess.pretrain.common import TRACKING_CONFIG, initial_state


EVENT_DTYPE = np.dtype([("x", np.int32), ("y", np.int32), ("p", np.int8), ("t", np.float64)])
WINDOW_US = 50_000
DEPTH_PNG_SCALE = 256.0


def frame_pairs():
    groups = defaultdict(dict)
    for event, depth in split_pairs("mvsec", ("train", "test")):
        if event.parts[0] == "train":
            sequence = "outdoor_day2"
            offset = {"train": 0, "validation": 8524}[event.parts[2]]
        else:
            sequence = event.parts[1].removeprefix("mvsec_")
            offset = 0
        frame = int(event.stem.removeprefix("event_image_")) + offset
        groups[sequence][frame] = event, depth
    return groups


def stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def messages(reader, topic):
    connections = [conn for conn in reader.connections if conn.topic == topic]
    if not connections:
        raise ValueError(f"Missing ROS topic {topic} in {reader.paths}")
    for conn, _, raw in reader.messages(connections=connections):
        yield reader.deserialize(raw, conn.msgtype)


def depth_frames(reader):
    for msg in messages(reader, "/davis/left/depth_image_rect"):
        if msg.encoding.upper() != "32FC1":
            raise ValueError(f"Expected 32FC1 MVSEC depth, got {msg.encoding}")
        dtype = ">f4" if msg.is_bigendian else "<f4"
        depth = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data, strides=(msg.step, 4))
        yield round(stamp_seconds(msg.header.stamp) * 1e6), depth


def event_packets(reader):
    # Bag record times can precede the timestamps of events in the same packet.
    for msg in messages(reader, "/davis/left/events"):
        if msg.events:
            values = ((e.x, e.y, e.polarity, stamp_seconds(e.ts)) for e in msg.events)
            packet = np.fromiter(values, dtype=EVENT_DTYPE, count=len(msg.events))
            yield packet[np.argsort(packet["t"], kind="stable")]


def event_windows(reader, frames):
    packets = event_packets(reader)
    buffer = deque()
    last_time = float("-inf")
    for timestamp, depth in frames:
        start, end = (timestamp - WINDOW_US) / 1e6, timestamp / 1e6
        while buffer and buffer[0]["t"][-1] < start:
            buffer.popleft()
        while last_time < end:
            packet = next(packets, None)
            if packet is None:
                break
            last_time = max(last_time, packet["t"][-1])
            if packet["t"][-1] >= start:
                buffer.append(packet)
        parts = []
        for packet in buffer:
            left, right = np.searchsorted(packet["t"], (start, end))
            if right > left:
                parts.append(packet[left:right])
        events = np.concatenate(parts) if parts else np.empty(0, dtype=EVENT_DTYPE)
        t = np.rint((events["t"] - start) * 1e6).astype(np.int64)
        yield timestamp, depth, events, np.clip(t, 0, WINDOW_US - 1)


def prepare_sequence(sequence, pairs, raw_root, output_root):
    split = "train" if sequence == "outdoor_day2" else "test"
    raw = raw_root / split / sequence
    config = TRACKING_CONFIG
    positive, negative = initial_state(config)
    previous = None
    saved = 0
    with AnyReader([raw / f"{sequence}_data.bag"]) as data, AnyReader([raw / f"{sequence}_gt.bag"]) as gt:
        for frame, (timestamp, depth, events, t) in enumerate(event_windows(data, depth_frames(gt))):
            if previous is not None and timestamp - previous >= 100_000:
                positive.fill(0)
                negative.fill(0)
            # Frames removed by the published split still contribute to subsequent event images.
            rgb, positive, negative, _ = make_event_image(
                events["x"], events["y"], events["p"], t, 0, WINDOW_US, WINDOW_US, positive, negative, config
            )
            previous = timestamp
            if frame in pairs:
                event_path, depth_path = pairs[frame]
                valid_depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
                encoded = np.clip(np.rint(valid_depth * DEPTH_PNG_SCALE), 0, 65535).astype(np.uint16)
                write_image(output_root / depth_path, encoded)
                write_rgb(output_root / event_path, rgb)
                saved += 1
                if saved == len(pairs):
                    break
    if saved != len(pairs):
        raise ValueError(f"{sequence}: found {saved} of {len(pairs)} expected depth frames")
    return saved


def main():
    groups = frame_pairs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DOWNSTREAM_DATA_ROOT / "mvsec-ori")
    parser.add_argument("--output-root", type=Path, default=DOWNSTREAM_DATA_ROOT / "mvsec-depth")
    parser.add_argument("--sequence", choices=sorted(groups), nargs="+")
    args = parser.parse_args()
    for sequence in dict.fromkeys(args.sequence or groups):
        saved = prepare_sequence(sequence, groups[sequence], args.raw_root, args.output_root)
        print(f"{sequence}: {saved} event/depth pairs", flush=True)


if __name__ == "__main__":
    main()
