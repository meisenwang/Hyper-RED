from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from dataset.transform import NormalizeImage, PrepareForNet, Resize
from dataset.split_utils import read_two_column_splits


class DSECDepth(Dataset):
    def __init__(
        self,
        filelist_paths,
        mode,
        size=(640, 480),
        disparity_scale=1.0 / 256.0,
        q_key="cams_03",
        event_root=None,
        random_horizontal_flip_prob=0.0,
    ):
        self.mode = mode
        self.size = size
        self.disparity_scale = float(disparity_scale)
        self.q_key = q_key
        self.random_horizontal_flip_prob = float(random_horizontal_flip_prob)
        self._depth_params = {}

        self.filelist = read_two_column_splits(filelist_paths, event_root=event_root)

        net_w, net_h = size
        self.transform = Compose([
            Resize(
                width=net_w,
                height=net_h,
                resize_target=True,
                keep_aspect_ratio=False,
                ensure_multiple_of=16,
                resize_method="lower_bound",
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

    def _sequence_root(self, path):
        path = Path(path)
        for parent in path.parents:
            if (parent / "calibration" / "cam_to_cam.yaml").is_file():
                return parent
        raise FileNotFoundError(f"Cannot locate DSEC sequence root for: {path}")

    def _get_depth_params(self, path):
        sequence_root = self._sequence_root(path)
        if sequence_root not in self._depth_params:
            calib_path = sequence_root / "calibration" / "cam_to_cam.yaml"
            with open(calib_path, "r") as f:
                calib = yaml.safe_load(f)
            q = np.asarray(calib["disparity_to_depth"][self.q_key], dtype=np.float32)
            self._depth_params[sequence_root] = (float(q[2, 3]), float(q[3, 2]), float(q[3, 3]))
        return self._depth_params[sequence_root]

    def _disparity_to_depth(self, disparity_path):
        raw = cv2.imread(disparity_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Cannot read DSEC disparity map: {disparity_path}")

        disparity = raw.astype("float32") * self.disparity_scale
        focal_or_q23, inv_baseline_or_q32, q33 = self._get_depth_params(disparity_path)

        valid = disparity > 0
        depth = np.zeros_like(disparity, dtype="float32")
        denom = inv_baseline_or_q32 * disparity + q33
        depth[valid] = focal_or_q23 / denom[valid]
        depth[~np.isfinite(depth)] = 0.0
        return depth

    def __getitem__(self, item):
        image_path, disparity_path = self.filelist[item]

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read DSEC event image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

        depth = self._disparity_to_depth(disparity_path)
        if self.mode == "train" and self.random_horizontal_flip_prob > 0:
            if np.random.random() < self.random_horizontal_flip_prob:
                image = np.ascontiguousarray(image[:, ::-1])
                depth = np.ascontiguousarray(depth[:, ::-1])

        sample = self.transform({"image": image, "depth": depth})
        sample["image"] = torch.from_numpy(sample["image"])
        sample["depth"] = torch.from_numpy(sample["depth"])
        sample["valid_mask"] = sample["depth"] > 0
        sample["image_path"] = image_path
        sample["disparity_path"] = disparity_path
        return sample

    def __len__(self):
        return len(self.filelist)
