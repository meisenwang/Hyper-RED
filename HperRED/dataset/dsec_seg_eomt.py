from pathlib import Path

import cv2
import numpy as np
import torch

from .event_utils import to_tensor
from HperRED.paths import DOWNSTREAM_DATA_ROOT


DEFAULT_EVENT_ROOT = DOWNSTREAM_DATA_ROOT / "dsec-seg" / "event_repr_center50"
DEFAULT_LABEL_ROOT = DOWNSTREAM_DATA_ROOT / "dsec-seg" / "labels"


class DSECSegEoMT(torch.utils.data.Dataset):
    def __init__(
        self,
        split="train",
        event_root=DEFAULT_EVENT_ROOT,
        label_root=DEFAULT_LABEL_ROOT,
        W=None,
        H=None,
        num_classes=11,
        ignore_index=255,
        skip_first_per_sequence=0,
    ):
        self.split = split
        self.event_root = Path(event_root)
        self.label_root = Path(label_root)
        self.W = W
        self.H = H
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.skip_first_per_sequence = max(0, int(skip_first_per_sequence))

        event_dir = self.event_root / split
        label_dir = self.label_root / split
        if not event_dir.is_dir():
            raise FileNotFoundError(f"DSEC event split does not exist: {event_dir}")
        if not label_dir.is_dir():
            raise FileNotFoundError(f"DSEC label split does not exist: {label_dir}")

        self.samples = []
        skipped = 0
        sequence_to_labels = {}
        for label_path in sorted(label_dir.glob("*/11classes/*.png")):
            sequence = label_path.parent.parent.name
            sequence_to_labels.setdefault(sequence, []).append(label_path)

        for sequence, label_paths in sorted(sequence_to_labels.items()):
            for seq_index, label_path in enumerate(sorted(label_paths)):
                if seq_index < self.skip_first_per_sequence:
                    skipped += 1
                    continue
                event_path = event_dir / sequence / label_path.name
                if event_path.is_file():
                    self.samples.append((event_path, label_path))

        if len(self.samples) == 0:
            raise RuntimeError(f"No DSEC segmentation samples found in {event_dir} and {label_dir}")

        print(
            f"[DSECSegEoMT] split={split}, samples={len(self.samples)}, "
            f"skip_first_per_sequence={self.skip_first_per_sequence}, skipped={skipped}, "
            f"event_root={self.event_root}, label_root={self.label_root}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        event_path, label_path = self.samples[index]

        event = cv2.imread(str(event_path), cv2.IMREAD_COLOR)
        if event is None:
            raise FileNotFoundError(f"Could not read event image: {event_path}")
        event = cv2.cvtColor(event, cv2.COLOR_BGR2RGB)

        label = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f"Could not read semantic label: {label_path}")

        if self.W is not None and self.H is not None:
            event = cv2.resize(event, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, (self.W, self.H), interpolation=cv2.INTER_NEAREST)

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


class DSEC_SEG_EOMT_TRAIN(DSECSegEoMT):
    def __init__(self, split="train", **kwargs):
        super().__init__(split="train", **kwargs)


class DSEC_SEG_EOMT_TEST(DSECSegEoMT):
    def __init__(self, split="test", **kwargs):
        super().__init__(split="test", **kwargs)
