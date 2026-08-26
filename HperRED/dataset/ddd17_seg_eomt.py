from pathlib import Path

import cv2
import numpy as np
import torch

from .event_utils import to_tensor
from HperRED.paths import DOWNSTREAM_DATA_ROOT


DEFAULT_EVENT_ROOT = DOWNSTREAM_DATA_ROOT / "ddd17-seg" / "event_repr_causal50_labelnative"
DEFAULT_LABEL_ROOT = DOWNSTREAM_DATA_ROOT / "ddd17-seg" / "labels_6classes"


class DDD17SegEoMT(torch.utils.data.Dataset):
    def __init__(
        self,
        split="train",
        event_root=DEFAULT_EVENT_ROOT,
        label_root=DEFAULT_LABEL_ROOT,
        W=None,
        H=None,
        num_classes=6,
        ignore_index=255,
        random_horizontal_flip_prob=0.0,
        event_channel_thresholds=None,
        event_channel_scales=None,
    ):
        self.split = split
        self.event_root = Path(event_root)
        self.label_root = Path(label_root)
        self.W = W
        self.H = H
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.random_horizontal_flip_prob = float(random_horizontal_flip_prob)
        if not 0.0 <= self.random_horizontal_flip_prob <= 1.0:
            raise ValueError(
                "random_horizontal_flip_prob must be in [0, 1], "
                f"got {self.random_horizontal_flip_prob}"
            )
        self.event_channel_transform_enabled = (
            event_channel_thresholds is not None or event_channel_scales is not None
        )
        if isinstance(event_channel_thresholds, str):
            event_channel_thresholds = [
                float(value.strip()) for value in event_channel_thresholds.split(",") if value.strip()
            ]
        if isinstance(event_channel_scales, str):
            event_channel_scales = [
                float(value.strip()) for value in event_channel_scales.split(",") if value.strip()
            ]
        if event_channel_thresholds is None:
            event_channel_thresholds = [0.0, 0.0, 0.0]
        if event_channel_scales is None:
            event_channel_scales = [1.0, 1.0, 1.0]
        if len(event_channel_thresholds) != 3:
            raise ValueError(
                "event_channel_thresholds must contain 3 RGB values, "
                f"got {len(event_channel_thresholds)}"
            )
        if len(event_channel_scales) != 3:
            raise ValueError(
                "event_channel_scales must contain 3 RGB values, "
                f"got {len(event_channel_scales)}"
            )
        self.event_channel_thresholds = np.asarray(event_channel_thresholds, dtype=np.float32)
        self.event_channel_scales = np.asarray(event_channel_scales, dtype=np.float32)
        if np.any(self.event_channel_thresholds < 0) or np.any(self.event_channel_thresholds > 255):
            raise ValueError(
                "event_channel_thresholds values must be in [0, 255], "
                f"got {self.event_channel_thresholds.tolist()}"
            )
        if np.any(self.event_channel_scales < 0):
            raise ValueError(
                "event_channel_scales values must be non-negative, "
                f"got {self.event_channel_scales.tolist()}"
            )

        event_dir = self.event_root / split
        label_dir = self.label_root / split
        if not event_dir.is_dir():
            raise FileNotFoundError(f"DDD17 event split does not exist: {event_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"DDD17 label split does not exist: {label_dir}")

        self.samples = []
        for label_path in sorted(label_dir.glob("*/*.png")):
            sequence = label_path.parent.name
            event_path = event_dir / sequence / label_path.name
            if event_path.is_file():
                self.samples.append((event_path, label_path))

        if len(self.samples) == 0:
            raise RuntimeError(f"No DDD17 segmentation samples found in {event_dir} and {label_dir}")

        print(
            f"[DDD17SegEoMT] split={split}, samples={len(self.samples)}, "
            f"event_root={self.event_root}, label_root={self.label_root}, "
            f"event_channel_transform_enabled={self.event_channel_transform_enabled}, "
            f"event_channel_thresholds={self.event_channel_thresholds.tolist()}, "
            f"event_channel_scales={self.event_channel_scales.tolist()}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        event_path, label_path = self.samples[index]

        event = cv2.imread(str(event_path), cv2.IMREAD_COLOR)
        if event is None:
            raise FileNotFoundError(f"Could not read event image: {event_path}")
        event = cv2.cvtColor(event, cv2.COLOR_BGR2RGB)
        if self.event_channel_transform_enabled:
            event_float = event.astype(np.float32)
            thresholds = self.event_channel_thresholds.reshape(1, 1, 3)
            scales = self.event_channel_scales.reshape(1, 1, 3)
            event_float = np.where(event_float >= thresholds, event_float * scales, 0.0)
            event = np.clip(np.rint(event_float), 0.0, 255.0).astype(np.uint8)

        label = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f"Could not read semantic label: {label_path}")

        values = np.unique(label)
        invalid = values[(values != self.ignore_index) & ((values < 0) | (values >= self.num_classes))]
        if invalid.size > 0:
            raise ValueError(f"{label_path}: invalid DDD17 label values: {invalid.tolist()}")

        if self.W is not None and self.H is not None:
            event = cv2.resize(event, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, (self.W, self.H), interpolation=cv2.INTER_NEAREST)

        if self.random_horizontal_flip_prob > 0.0 and torch.rand(()).item() < self.random_horizontal_flip_prob:
            event = np.ascontiguousarray(event[:, ::-1])
            label = np.ascontiguousarray(label[:, ::-1])

        event = to_tensor(event)
        seg_mask = torch.from_numpy(label.astype(np.int64))

        class_labels = torch.unique(seg_mask)
        valid = (class_labels != self.ignore_index) & (class_labels >= 0) & (class_labels < self.num_classes)
        class_labels = class_labels[valid].long()
        if class_labels.numel() > 0:
            mask_labels = torch.stack([seg_mask == class_id for class_id in class_labels], dim=0)
        else:
            mask_labels = torch.zeros((0, *seg_mask.shape), dtype=torch.bool)

        target = {
            "masks": mask_labels,
            "labels": class_labels,
            "seg_masks": seg_mask,
            "image_id": str(label_path.relative_to(self.label_root)),
        }
        return event, target


class DDD17_SEG_EOMT_TRAIN(DDD17SegEoMT):
    def __init__(self, split="train", **kwargs):
        super().__init__(split="train", **kwargs)


class DDD17_SEG_EOMT_TEST(DDD17SegEoMT):
    def __init__(self, split="test", **kwargs):
        super().__init__(split="test", **kwargs)
