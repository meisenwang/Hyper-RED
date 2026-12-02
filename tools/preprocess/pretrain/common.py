import gzip
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..event_representation import RepresentationConfig, update_counts


TRACKING_CONFIG = RepresentationConfig(
    sensor_w=346, sensor_h=260, c_event=0.5, k0=5e-6, kmin=1e-6,
    kmax=1.2e-5, recent_gamma=2.2, recent_floor=0.08, sum_scale=8.0,
    color_strength=0.16, gamma=0.9,
)
DRIVING_CONFIG = replace(TRACKING_CONFIG, c_event=1.0, sum_scale=4.0, color_strength=0.2, gamma=0.75)


def initial_state(config):
    shape = (config.sensor_h, config.sensor_w)
    return np.zeros(shape, np.float32), np.zeros(shape, np.float32)


def decay_gap(state, gap, reset_gap, config):
    zeros = initial_state(config)
    if reset_gap is not None and gap >= reset_gap:
        return zeros
    return update_counts(*state, *zeros, gap, config)


def read_selection(dataset):
    path = Path(__file__).with_name("selections") / f"{dataset}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return set(json.load(handle)["images"])


class PairWriter:
    def __init__(self, output):
        self.output = output
        self.names = set()
        for folder in ("images", "events"):
            (self.output / folder).mkdir(parents=True, exist_ok=True)

    def write(self, name, image, event_rgb):
        if name in self.names:
            raise ValueError(f"Duplicate output frame {name}")
        event_name = Path(name).with_suffix(".png").name
        frame_path = self.output / "images" / name
        event_path = self.output / "events" / event_name
        if isinstance(image, Path):
            shutil.copyfile(image, frame_path)
        elif not cv2.imwrite(str(frame_path), image):
            raise OSError(f"Cannot encode RGB frame {name}")
        if not cv2.imwrite(str(event_path), event_rgb[..., ::-1]):
            raise OSError(f"Cannot encode event frame {name}")
        self.names.add(name)
