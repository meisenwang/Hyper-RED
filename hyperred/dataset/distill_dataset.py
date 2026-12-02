import random
from pathlib import Path

import torch

from .admin import env_settings
from .event_utils import prepare_data, prepare_mask_from_event_image, to_tensor


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
EVENT_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class NoImageEventPairs(RuntimeError):
    pass


class ImageEventPairDataset(torch.utils.data.Dataset):
    def __init__(self, name, image_dir, event_dir, W=640, H=480, S=1):
        self.name = name
        self.image_dir = Path(image_dir)
        self.event_dir = Path(event_dir)
        self.W = W
        self.H = H
        self.S = S

        event_paths = {}
        for event_path in self.event_dir.iterdir():
            if event_path.is_file() and event_path.suffix.lower() in EVENT_SUFFIXES:
                event_paths.setdefault(event_path.stem, event_path)

        self.samples = []
        for image_path in self.image_dir.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            event_path = event_paths.get(image_path.stem)
            if event_path is not None:
                self.samples.append((image_path, event_path))

        if len(self.samples) == 0:
            raise NoImageEventPairs(
                f"No image/event pairs found for {name}: "
                f"{self.image_dir} <-> {self.event_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, event_path = self.samples[index]
        images = prepare_data(str(image_path), W=self.W * self.S, H=self.H * self.S)
        events = prepare_data(str(event_path), W=self.W * self.S, H=self.H * self.S)
        masks = prepare_mask_from_event_image(events, W=self.W * self.S, H=self.H * self.S)
        return to_tensor(images), to_tensor(events), masks


class DistillDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        W=640,
        H=480,
        S=1,
        samples_per_epoch=100000,
        p_datasets=None,
        data_root=None,
        include_datasets=None,
        exclude_datasets=None,
    ):
        data_root = data_root or env_settings().pretrain_dir
        self.data_root = Path(data_root)
        if not self.data_root.is_dir():
            raise FileNotFoundError(f"Pretrain data root does not exist: {self.data_root}")

        include_datasets = set(include_datasets) if include_datasets else None
        exclude_datasets = set(exclude_datasets) if exclude_datasets else set()
        self.datasets = []
        if include_datasets is None:
            pair_dirs = {
                image_dir.parent for image_dir in self.data_root.rglob("images")
                if (image_dir.parent / "events").is_dir()
            }
            pair_dirs = {
                path for path in pair_dirs
                if not any(parent in pair_dirs for parent in path.parents)
            }
        else:
            pair_dirs = {self.data_root / name for name in include_datasets}

        for dataset_dir in sorted(pair_dirs):
            image_dir = dataset_dir / "images"
            event_dir = dataset_dir / "events"
            dataset_name = dataset_dir.relative_to(self.data_root).as_posix()
            if dataset_name in exclude_datasets:
                continue
            try:
                dataset = ImageEventPairDataset(
                    name=dataset_name, image_dir=image_dir, event_dir=event_dir,
                    W=W, H=H, S=S,
                )
            except NoImageEventPairs as error:
                if include_datasets is not None:
                    raise
                print(f"[DistillDataset] skip {dataset_name}: {error}")
                continue
            self.datasets.append(dataset)

        if len(self.datasets) == 0:
            raise RuntimeError(f"No pretrain datasets found under {self.data_root}")

        # Weight datasets by pair count so each image/event pair is equally likely.
        if p_datasets is None:
            p_datasets = [len(d) for d in self.datasets]
        p_total = sum(p_datasets)
        self.p_datasets = [x / p_total for x in p_datasets]

        self.samples_per_epoch = samples_per_epoch
        print("[DistillDataset] data_root:", self.data_root)
        if exclude_datasets:
            print("[DistillDataset] excluded:", ", ".join(sorted(exclude_datasets)))
        for dataset in self.datasets:
            print(f"[DistillDataset] {dataset.name}: {len(dataset)} pairs")

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, index):
        dataset = random.choices(self.datasets, self.p_datasets)[0]
        sample_id = random.randint(0, len(dataset) - 1)
        images, events, masks = dataset[sample_id]
        return images, events, masks  # [3,H,W], [3,H,W], [H//16,W//16,1]


if __name__ == "__main__":
    dataset = DistillDataset()
    dataLoader = torch.utils.data.DataLoader(dataset=dataset, batch_size=64, shuffle=True)
    for i,(images,events,masks) in enumerate(dataLoader):
        print(images.shape,events.shape,masks.shape,torch.mean(masks))
