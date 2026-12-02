import cv2
import torch
import numpy as np


cv2.setNumThreads(1)


def prepare_data(image_path, W, H):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(cv2.resize(image, (W, H)), cv2.COLOR_BGR2RGB)


def prepare_mask_from_event_image(evimg, W, H):
    quarter = cv2.resize(evimg, (int(W // 4), int(H // 4)))
    patches = cv2.resize(quarter, (int(W // 16), int(H // 16)))
    occupied = patches.sum(axis=-1, keepdims=True) > 0
    return torch.from_numpy(occupied.astype(np.float32))


def to_tensor(frame):
    mean = torch.tensor((0.485, 0.456, 0.406))
    std = torch.tensor((0.229, 0.224, 0.225))
    channels = torch.from_numpy(frame).movedim(-1, 0).contiguous()
    centered = channels.div(255.0) - mean[:, None, None]
    return centered.div_(std[:, None, None])
