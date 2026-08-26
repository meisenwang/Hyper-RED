import cv2
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from dataset.transform import NormalizeImage, PrepareForNet, Resize
from dataset.split_utils import read_two_column_splits


class MVSECDepth(Dataset):
    def __init__(
        self,
        filelist_paths,
        mode,
        size=(346, 260),
        depth_scale=0.01,
    ):
        self.mode = mode
        self.size = size
        self.depth_scale = float(depth_scale)

        self.filelist = read_two_column_splits(filelist_paths)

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

    def __getitem__(self, item):
        image_path, depth_path = self.filelist[item]

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read MVSEC event image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Cannot read MVSEC depth map: {depth_path}")
        depth = depth.astype("float32") * self.depth_scale

        sample = self.transform({"image": image, "depth": depth})
        sample["image"] = torch.from_numpy(sample["image"])
        sample["depth"] = torch.from_numpy(sample["depth"])
        sample["valid_mask"] = sample["depth"] > 0
        sample["image_path"] = image_path
        sample["depth_path"] = depth_path
        return sample

    def __len__(self):
        return len(self.filelist)
