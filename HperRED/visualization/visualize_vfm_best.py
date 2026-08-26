#!/usr/bin/env python
import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[2]
DEPTH_ROOT = REPO_ROOT / "depth_anything_v2" / "metric_depth"
for item in (REPO_ROOT, DEPTH_ROOT):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

from dataset.dsec import DSECDepth
from dataset.mvsec import MVSECDepth
from HperRED.dataset import DDD17_SEG_EOMT_TEST, DSEC_SEG_EOMT_TEST
from HperRED.downstream.eomt_transfer_utils import move_targets_to_device, targets_to_per_pixel
from HperRED.downstream.transfer_dsec_eomt import (
    build_segmentor as build_dsec_segmentor,
    collate_eomt,
)
from HperRED.downstream.transfer_ncaltech101_cls import (
    EventClassifier,
    NCaltech101Dataset,
    make_val_transform,
)
from HperRED.models import (
    DEFAULT_EOMT_WEIGHTS,
    EoMT_ViTL,
    to_per_pixel_logits_semantic,
)
from HperRED.models.build_depther_dav2 import build_dav2_depther
from HperRED.paths import (
    DOWNSTREAM_DATA_ROOT,
    PRETRAIN_DATA_ROOT,
    PRETRAINED_ROOT,
    VFM_BEST_ROOT,
)


OUTPUT_ROOT = VFM_BEST_ROOT / "visualizations"
BEST_ROOT = VFM_BEST_ROOT
PRETRAIN_EVENT_WEIGHT = Path(
    VFM_BEST_ROOT
    / "pretraining"
    / "vitl16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto"
    / "checkpoints"
    / "vitl16_Event_Encoder_EP13.pth"
)
VITL_DEPTH_HEAD = PRETRAINED_ROOT / "depth_anything_v2_metric_vkitti_vitl.pth"
COCO_PANOPTIC_EOMT_LARGE = PRETRAINED_ROOT / "coco_panoptic_eomt_large_640.bin"
DSEC_RGB_ROOT = PRETRAIN_DATA_ROOT / "DSEC_v2e_slomo"
DDD17_RGB_ROOT = DOWNSTREAM_DATA_ROOT / "ddd17-seg" / "ddd17_seg" / "data"
MVSEC_RGB_ROOT = PRETRAIN_DATA_ROOT / "MVSEC" / "images"


DSEC_SEG_PALETTE = np.array(
    [
        [128, 128, 128],
        [70, 70, 70],
        [190, 153, 153],
        [220, 20, 60],
        [153, 153, 153],
        [128, 64, 128],
        [244, 35, 232],
        [107, 142, 35],
        [0, 0, 142],
        [102, 102, 156],
        [220, 220, 0],
    ],
    dtype=np.uint8,
)
DDD17_PALETTE = np.array(
    [
        [128, 64, 128],
        [70, 70, 70],
        [0, 0, 142],
        [107, 142, 35],
        [220, 20, 60],
        [0, 0, 230],
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class SegConfig:
    key: str
    display: str
    task_dir: str
    dataset_dir: str
    checkpoint: Path
    event_root: Path
    label_root: Path
    width: int
    height: int
    num_classes: int
    palette: np.ndarray
    load_eomt_decoder: bool
    eomt_weight: Path | None
    rgb_root: Path | None = None
    num_blocks: int | None = None
    skip_first_per_sequence: int = 0


@dataclass(frozen=True)
class DepthConfig:
    key: str
    display: str
    task_dir: str
    dataset_dir: str
    checkpoint: Path
    test_file: Path
    width: int
    height: int
    max_depth: float
    min_depth: float
    head_weight: Path | None
    load_head: bool
    scale_name: str
    scale_value: float
    rgb_root: Path | None = None


@dataclass(frozen=True)
class ClsConfig:
    key: str
    display: str
    task_dir: str
    dataset_dir: str
    checkpoint: Path
    data_root: Path
    eval_split: str
    exclude_classes: tuple[str, ...]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


SEG_CONFIGS = {
    "dsec_seg": SegConfig(
        key="dsec_seg",
        display="DSEC-Seg",
        task_dir="segmentation",
        dataset_dir="dsec",
        checkpoint=BEST_ROOT / "seg/dsec/best_vitl/checkpoints/best.pth",
        event_root=DOWNSTREAM_DATA_ROOT / "dsec-seg" / "event_repr_center50",
        label_root=DOWNSTREAM_DATA_ROOT / "dsec-seg" / "labels",
        rgb_root=DSEC_RGB_ROOT,
        width=640,
        height=440,
        num_classes=11,
        palette=DSEC_SEG_PALETTE,
        load_eomt_decoder=False,
        eomt_weight=None,
        num_blocks=4,
        skip_first_per_sequence=3,
    ),
    "ddd17_seg": SegConfig(
        key="ddd17_seg",
        display="DDD17-Seg",
        task_dir="segmentation",
        dataset_dir="ddd17",
        checkpoint=BEST_ROOT / "seg/ddd17/best_vitl/checkpoints/best.pth",
        event_root=DOWNSTREAM_DATA_ROOT / "ddd17-seg" / "event_repr_causal50_labelnative",
        label_root=DOWNSTREAM_DATA_ROOT / "ddd17-seg" / "labels_6classes",
        rgb_root=DDD17_RGB_ROOT,
        width=704,
        height=416,
        num_classes=6,
        palette=DDD17_PALETTE,
        load_eomt_decoder=True,
        eomt_weight=COCO_PANOPTIC_EOMT_LARGE,
    ),
}

DEPTH_CONFIGS = {
    "dsec_depth": DepthConfig(
        key="dsec_depth",
        display="DSEC-Depth",
        task_dir="depth",
        dataset_dir="dsec",
        checkpoint=BEST_ROOT / "depth/dsec/best_vitl/best.pth",
        test_file=REPO_ROOT / "splits" / "dsec_depth_validation.txt.gz",
        width=640,
        height=480,
        min_depth=0.1,
        max_depth=80.0,
        head_weight=None,
        load_head=False,
        scale_name="disparity_scale",
        scale_value=0.00390625,
        rgb_root=DSEC_RGB_ROOT,
    ),
    "mvsec_depth": DepthConfig(
        key="mvsec_depth",
        display="MVSEC-Depth",
        task_dir="depth",
        dataset_dir="mvsec",
        checkpoint=BEST_ROOT / "depth/mvsec/best_vitl/best.pth",
        test_file=REPO_ROOT / "splits" / "mvsec_depth_test.txt.gz",
        width=346,
        height=260,
        min_depth=0.1,
        max_depth=30.0,
        head_weight=VITL_DEPTH_HEAD,
        load_head=True,
        scale_name="depth_scale",
        scale_value=0.01,
        rgb_root=MVSEC_RGB_ROOT,
    ),
}

CLS_CONFIGS = {
    "ncaltech101_cls": ClsConfig(
        key="ncaltech101_cls",
        display="N-Caltech101",
        task_dir="classification",
        dataset_dir="n-caltech101",
        checkpoint=BEST_ROOT / "cls/n-caltech101/best_vitl/checkpoints/best.pth",
        data_root=DOWNSTREAM_DATA_ROOT / "n-caltech101-cls",
        eval_split="test",
        exclude_classes=("background_google",),
        mean=(
            0.07345665057179958,
            0.044384568266469575,
            0.07111679748300691,
        ),
        std=(
            0.1123363415472064,
            0.0871208312838255,
            0.1125534886378027,
        ),
    )
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select and save top-k visualizations for the ViT-L vfm-best downstream checkpoints."
    )
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--black-threshold", type=int, default=8)
    parser.add_argument("--depth-cmap", default="turbo")
    parser.add_argument("--depth-percentiles", nargs=2, type=float, default=[2.0, 98.0])
    parser.add_argument(
        "--depth-recolor-from-manifest",
        action="store_true",
        help="Only redraw the already selected depth samples from manifest.json instead of scanning full depth sets.",
    )
    parser.add_argument(
        "--attach-rgb-from-manifest",
        action="store_true",
        help="Add RGB files to already selected manifest samples without rerunning model inference.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["segmentation", "depth", "classification"],
        choices=["segmentation", "depth", "classification"],
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["dsec_seg", "ddd17_seg", "dsec_depth", "mvsec_depth", "ncaltech101_cls"],
        choices=list(SEG_CONFIGS) + list(DEPTH_CONFIGS) + list(CLS_CONFIGS),
    )
    parser.add_argument("--no-clean", action="store_true", help="Do not remove old gt/event/result png files first.")
    parser.add_argument("--save-raw-depth-npy", action="store_true")
    return parser.parse_args()


def log(message):
    print(f"[{time.strftime('%F %T')}] {message}", flush=True)


def clean_output_dirs(root, clean=True):
    root = Path(root)
    for name in ("gt", "event", "rgb", "result", "pred"):
        path = root / name
        if clean and path.is_dir():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    return {name: root / name for name in ("gt", "event", "rgb", "result", "pred")}


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_model_state(path, map_location="cpu"):
    checkpoint = torch.load(str(path), map_location=map_location)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Visualization checkpoint must contain a 'model' state dictionary: {path}")
    state = checkpoint["model"]
    if not isinstance(state, dict):
        raise ValueError(f"Visualization checkpoint has an invalid 'model' state dictionary: {path}")
    return state


def safe_stem(path, index=None):
    path = Path(path)
    parts = [part for part in path.parts[-4:] if part not in {"/", ""}]
    stem = "__".join(parts)
    stem = stem.rsplit(".", 1)[0]
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)
    if index is not None:
        return f"{index:02d}_{stem}"
    return stem


def read_event_rgb(path, size=None):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read event image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if size is not None:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    return image


def _rgb_candidate_paths(dataset_key, event_path, rgb_root):
    """Return exact RGB paths for the local dataset layouts."""
    event_path = Path(event_path)
    rgb_root = Path(rgb_root) if rgb_root is not None else None
    if rgb_root is None:
        return []

    frame_name = event_path.stem
    candidates = []
    if dataset_key.startswith("dsec_"):
        if dataset_key == "dsec_seg":
            sequence = event_path.parent.name
            split = event_path.parent.parent.name
        else:
            sequence = event_path.parents[2].name
            split = None
        roots = [rgb_root / split / "images"] if split else []
        roots += [rgb_root / "train" / "images", rgb_root / "test" / "images", rgb_root / "images"]
        for root in roots:
            candidates.append(root / f"{sequence}__frame_{frame_name}.png")
    elif dataset_key == "ddd17_seg":
        sequence = event_path.parent.name
        frame_id = frame_name.removeprefix("segmentation_")
        candidates.extend(
            [
                rgb_root / sequence / "imgs" / f"img_{frame_id}.png",
                rgb_root / sequence / "rgb" / f"img_{frame_id}.png",
            ]
        )
    elif dataset_key == "mvsec_depth":
        sequence = event_path.parents[2].name
        frame_match = frame_name.rsplit("_", 1)[-1]
        try:
            frame_index = int(frame_match)
        except ValueError:
            frame_index = None
        # Prefer a dataset-local RGB directory when it has been populated.
        candidates.extend(
            [
                event_path.parents[2] / "rgb" / f"rgb_{frame_name}.png",
                event_path.parents[2] / "rgb" / f"{frame_name}.png",
                event_path.parents[2] / "rgb" / f"image_{frame_name}.png",
            ]
        )
        if frame_index is not None:
            # The released MVSEC preprocessed RGB subset uses source frame ids.
            for source_index in (frame_index, frame_index + 10000):
                candidates.append(rgb_root / f"{sequence.removeprefix('mvsec_')}__frame_{source_index:06d}.png")
    return candidates


def resolve_rgb_path(dataset_key, event_path, rgb_root):
    candidates = _rgb_candidate_paths(dataset_key, event_path, rgb_root)
    for candidate in candidates:
        if candidate.is_file():
            return candidate, "exact"

    # MVSEC's local RGB export is sparse. Keep a nearest source RGB only when
    # an exact frame is absent and record that fact in the manifest.
    if dataset_key == "mvsec_depth" and rgb_root is not None:
        event_path = Path(event_path)
        sequence = event_path.parents[2].name.removeprefix("mvsec_")
        try:
            frame_index = int(event_path.stem.rsplit("_", 1)[-1]) + 10000
        except ValueError:
            return None, "missing"
        nearest = []
        for candidate in Path(rgb_root).glob(f"{sequence}__frame_*.png"):
            try:
                source_index = int(candidate.stem.rsplit("_", 1)[-1])
            except ValueError:
                continue
            nearest.append((abs(source_index - frame_index), candidate))
        if nearest:
            nearest.sort(key=lambda item: item[0])
            return nearest[0][1], "nearest"
    return None, "missing"


def save_rgb_panel(path, rgb_path, size):
    if rgb_path is None:
        raise FileNotFoundError(f"No RGB frame was found for visualization output: {path}")
    image = read_event_rgb(rgb_path, size=size)
    save_rgb(path, image)


def black_to_white(image, threshold=8):
    out = np.asarray(image).copy()
    if out.ndim == 2:
        mask = out <= threshold
        out[mask] = 255
        return out
    mask = np.all(out <= threshold, axis=-1)
    out[mask] = 255
    return out


def save_rgb(path, array):
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB").save(path)


def fit_rgb_size(array, size):
    image = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")
    if image.size != tuple(size):
        image = image.resize(tuple(size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def colorize_mask(mask, palette, ignore_index=255):
    mask = np.asarray(mask)
    out = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    valid = (mask >= 0) & (mask < len(palette))
    out[valid] = palette[mask[valid].astype(np.int64)]
    out[mask == ignore_index] = np.array([245, 245, 245], dtype=np.uint8)
    return out


def colorize_depth(depth, min_depth, max_depth, invalid_mask=None, vmin=None, vmax=None, cmap_name="turbo"):
    depth = np.asarray(depth, dtype=np.float32)
    vmin = float(min_depth if vmin is None else vmin)
    vmax = float(max_depth if vmax is None else vmax)
    if vmax <= vmin:
        vmax = vmin + 1e-6
    normalized = (depth - vmin) / max(vmax - vmin, 1e-6)
    normalized = np.clip(normalized, 0.0, 1.0)
    from matplotlib import colormaps

    color = (colormaps.get_cmap(cmap_name)(normalized)[..., :3] * 255.0).astype(np.uint8)
    if invalid_mask is not None:
        color[np.asarray(invalid_mask)] = np.array([255, 255, 255], dtype=np.uint8)
    return color


def robust_depth_limits(gt, valid_mask, min_depth, max_depth, percentiles):
    valid = np.asarray(valid_mask, dtype=bool)
    gt = np.asarray(gt, dtype=np.float32)
    values = gt[valid]
    values = values[np.isfinite(values)]
    values = values[(values >= float(min_depth)) & (values <= float(max_depth))]
    if values.size == 0:
        return float(min_depth), float(max_depth)
    lo_p, hi_p = sorted(float(item) for item in percentiles)
    lo = float(np.percentile(values, lo_p))
    hi = float(np.percentile(values, hi_p))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-6:
        lo = float(values.min())
        hi = float(values.max())
    lo = max(float(min_depth), lo)
    hi = min(float(max_depth), hi)
    if hi <= lo + 1e-6:
        center = 0.5 * (lo + hi)
        span = max(1.0, 0.02 * float(max_depth - min_depth))
        lo = max(float(min_depth), center - 0.5 * span)
        hi = min(float(max_depth), center + 0.5 * span)
    return lo, hi


def load_font(size):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def save_text_card(path, title, lines, width=820, height=360):
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    title_font = load_font(34)
    body_font = load_font(24)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(180, 180, 180), width=2)
    draw.text((28, 24), title, fill=(20, 20, 20), font=title_font)
    y = 88
    for line in lines:
        draw.text((28, y), line, fill=(35, 35, 35), font=body_font)
        y += 38
    image.save(path)


def per_sample_miou(pred, gt, num_classes, ignore_index=255):
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    valid_mask = gt != ignore_index
    ious = []
    for class_id in range(num_classes):
        pred_i = (pred == class_id) & valid_mask
        gt_i = (gt == class_id) & valid_mask
        union = pred_i | gt_i
        if not union.any():
            continue
        inter = pred_i & gt_i
        ious.append(float(inter.sum()) / float(union.sum()))
    if not ious:
        return 0.0
    return float(np.mean(ious))


def pixel_accuracy(pred, gt, ignore_index=255):
    pred = np.asarray(pred)
    gt = np.asarray(gt)
    valid = gt != ignore_index
    if not valid.any():
        return 0.0
    return float((pred[valid] == gt[valid]).mean())


def depth_metrics(pred, gt, valid):
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if valid.sum() < 10:
        return None
    diff = pred[valid] - gt[valid]
    rmse = float(np.sqrt(np.mean(np.square(diff))))
    abs_rel = float(np.mean(np.abs(diff) / np.maximum(gt[valid], 1e-6)))
    return {"rmse": rmse, "abs_rel": abs_rel, "valid_pixels": int(valid.sum())}


def update_top_candidates(candidates, item, top_k):
    candidates.append(item)
    candidates.sort(key=lambda value: value["sort_key"], reverse=True)
    if len(candidates) > top_k:
        candidates.pop()


class DepthCalibrationWrapper(nn.Module):
    def __init__(self, model, init_scale=1.0, init_bias=0.0):
        super().__init__()
        self.model = model
        self.register_buffer("depth_scale", torch.tensor(float(init_scale)))
        self.register_buffer("depth_bias", torch.tensor(float(init_bias)))

    @property
    def encoder(self):
        return self.model.encoder

    def forward(self, x):
        return self.model(x) * self.depth_scale + self.depth_bias


def build_ddd17_segmentor(cfg):
    kwargs = {
        "h": cfg.height // 16,
        "w": cfg.width // 16,
        "num_classes": cfg.num_classes,
        "eomt_weight": str(cfg.eomt_weight or DEFAULT_EOMT_WEIGHTS["vitl16"]),
        "load_eomt_decoder": cfg.load_eomt_decoder,
    }
    if cfg.num_blocks is not None:
        kwargs["num_blocks"] = cfg.num_blocks
    return EoMT_ViTL(**kwargs)


def build_seg_model(cfg, device):
    if cfg.key == "dsec_seg":
        model, _, _ = build_dsec_segmentor(
            arch="vitl16",
            h=cfg.height // 16,
            w=cfg.width // 16,
            eomt_weight=str(cfg.eomt_weight or DEFAULT_EOMT_WEIGHTS["vitl16"]),
            load_eomt_decoder=cfg.load_eomt_decoder,
            num_blocks=cfg.num_blocks,
        )
    elif cfg.key == "ddd17_seg":
        model = build_ddd17_segmentor(cfg)
    else:
        raise ValueError(cfg.key)
    state = load_model_state(cfg.checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def build_depth_model(cfg, device):
    model = build_dav2_depther(
        arch="vitl16",
        max_depth=cfg.max_depth,
        encoder_weight=None,
        head_weight=str(cfg.head_weight) if cfg.head_weight is not None else None,
        load_head=cfg.load_head,
    )
    model = DepthCalibrationWrapper(model)
    state = load_model_state(cfg.checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def build_cls_model(cfg, class_names, device):
    model = EventClassifier(
        arch="vitl16",
        num_classes=len(class_names),
        event_weight=str(PRETRAIN_EVENT_WEIGHT),
        pooling="cls",
        head_type="mlp",
        head_hidden_ratio=1.0,
    )
    state = load_model_state(cfg.checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def select_seg_dataset(cfg):
    if cfg.key == "dsec_seg":
        return DSEC_SEG_EOMT_TEST(
            split="test",
            event_root=cfg.event_root,
            label_root=cfg.label_root,
            W=cfg.width,
            H=cfg.height,
            skip_first_per_sequence=cfg.skip_first_per_sequence,
        )
    if cfg.key == "ddd17_seg":
        return DDD17_SEG_EOMT_TEST(
            split="test",
            event_root=cfg.event_root,
            label_root=cfg.label_root,
            W=cfg.width,
            H=cfg.height,
        )
    raise ValueError(cfg.key)


@torch.no_grad()
def run_segmentation(cfg, args, device):
    log(f"[{cfg.display}] loading dataset and model")
    dataset = select_seg_dataset(cfg)
    model = build_seg_model(cfg, device)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_eomt,
    )
    top = []
    scanned = 0
    start = time.time()
    for index, (events, targets) in enumerate(loader):
        if args.max_samples is not None and index >= args.max_samples:
            break
        scanned += 1
        events = events.to(device, non_blocking=True)
        targets = move_targets_to_device(targets, device)
        gt = targets_to_per_pixel(targets, ignore_index=255)[0]
        mask_logits, class_logits = model(events)
        mask_logits = F.interpolate(mask_logits, events.shape[-2:], mode="bilinear")
        pred = to_per_pixel_logits_semantic(mask_logits, class_logits).argmax(dim=1)[0]
        gt_np = gt.detach().cpu().numpy().astype(np.int64)
        pred_np = pred.detach().cpu().numpy().astype(np.int64)
        miou = per_sample_miou(pred_np, gt_np, cfg.num_classes)
        acc = pixel_accuracy(pred_np, gt_np)
        event_path, label_path = dataset.samples[index]
        update_top_candidates(
            top,
            {
                "sort_key": (miou, acc),
                "miou": miou,
                "pixel_accuracy": acc,
                "index": index,
                "event_path": str(event_path),
                "label_path": str(label_path),
                "image_id": targets[0].get("image_id", str(label_path)),
                "pred": pred_np,
                "gt": gt_np,
            },
            args.top_k,
        )
        if (index + 1) % 100 == 0:
            log(f"[{cfg.display}] processed {index + 1}/{len(dataset)} samples elapsed={time.time() - start:.1f}s")
    top.sort(key=lambda item: item["sort_key"], reverse=True)
    out_root = Path(args.output_root) / cfg.task_dir / cfg.dataset_dir
    dirs = clean_output_dirs(out_root, clean=not args.no_clean)
    manifest = []
    for rank, item in enumerate(top, start=1):
        stem = safe_stem(item["label_path"], rank)
        event = read_event_rgb(item["event_path"], size=(cfg.width, cfg.height))
        event = black_to_white(event, threshold=args.black_threshold)
        rgb_path, rgb_status = resolve_rgb_path(cfg.key, item["event_path"], cfg.rgb_root)
        save_rgb(dirs["event"] / f"{stem}.png", event)
        save_rgb_panel(dirs["rgb"] / f"{stem}.png", rgb_path, (cfg.width, cfg.height))
        save_rgb(dirs["gt"] / f"{stem}.png", colorize_mask(item["gt"], cfg.palette))
        save_rgb(dirs["result"] / f"{stem}.png", colorize_mask(item["pred"], cfg.palette))
        shutil.copyfile(dirs["result"] / f"{stem}.png", dirs["pred"] / f"{stem}.png")
        manifest.append(
            {
                "rank": rank,
                "index": item["index"],
                "score_name": "mIoU",
                "miou": item["miou"],
                "pixel_accuracy": item["pixel_accuracy"],
                "event_path": item["event_path"],
                "rgb_path": str(rgb_path) if rgb_path is not None else None,
                "rgb_status": rgb_status,
                "gt_path": item["label_path"],
                "saved_stem": stem,
            }
        )
    save_json(
        out_root / "manifest.json",
        {
            "task": "segmentation",
            "dataset": cfg.display,
            "checkpoint": str(cfg.checkpoint),
            "top_k": args.top_k,
            "scanned_samples": scanned,
            "selection": manifest,
        },
    )
    log(f"[{cfg.display}] saved {len(top)} samples to {out_root}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def build_depth_dataset(cfg):
    kwargs = {cfg.scale_name: cfg.scale_value}
    if cfg.key == "dsec_depth":
        return DSECDepth(str(cfg.test_file), "test", size=(cfg.width, cfg.height), **kwargs)
    if cfg.key == "mvsec_depth":
        return MVSECDepth(str(cfg.test_file), "test", size=(cfg.width, cfg.height), **kwargs)
    raise ValueError(cfg.key)


@torch.no_grad()
def run_depth_recolor_from_manifest(cfg, args, device):
    out_root = Path(args.output_root) / cfg.task_dir / cfg.dataset_dir
    manifest_path = out_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot recolor depth outputs without manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection = manifest.get("selection", [])
    if not selection:
        raise RuntimeError(f"manifest has no selected samples: {manifest_path}")

    log(f"[{cfg.display}] recoloring {len(selection)} selected depth samples from {manifest_path}")
    dataset = build_depth_dataset(cfg)
    model = build_depth_model(cfg, device)
    dirs = clean_output_dirs(out_root, clean=not args.no_clean)
    updated = []
    for item in selection:
        index = int(item["index"])
        sample = dataset[index]
        image = sample["image"].unsqueeze(0).to(device, non_blocking=True)
        gt = sample["depth"].unsqueeze(0).to(device, non_blocking=True)
        valid_mask = sample["valid_mask"].unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            pred = model(image)
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred[:, None], gt.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        mask = (valid_mask == 1) & (gt >= cfg.min_depth) & (gt <= cfg.max_depth)
        pred_np = pred[0].detach().cpu().numpy().astype(np.float32)
        gt_np = gt[0].detach().cpu().numpy().astype(np.float32)
        valid_np = mask[0].detach().cpu().numpy().astype(bool)
        metrics = depth_metrics(pred_np, gt_np, valid_np)
        if metrics is None:
            raise RuntimeError(f"Selected depth sample became invalid: dataset={cfg.key} index={index}")

        image_path = sample["image_path"]
        target_key = "disparity_path" if "disparity_path" in sample else "depth_path"
        target_path = sample[target_key]
        stem = item.get("saved_stem") or safe_stem(image_path, int(item.get("rank", len(updated) + 1)))
        event = read_event_rgb(image_path, size=(cfg.width, cfg.height))
        event = black_to_white(event, threshold=args.black_threshold)
        rgb_path, rgb_status = resolve_rgb_path(cfg.key, image_path, cfg.rgb_root)
        invalid = ~valid_np
        vmin, vmax = robust_depth_limits(
            gt_np,
            valid_np,
            cfg.min_depth,
            cfg.max_depth,
            args.depth_percentiles,
        )
        save_rgb(dirs["event"] / f"{stem}.png", event)
        save_rgb_panel(dirs["rgb"] / f"{stem}.png", rgb_path, (cfg.width, cfg.height))
        save_rgb(
            dirs["gt"] / f"{stem}.png",
            fit_rgb_size(
                colorize_depth(
                    gt_np,
                    cfg.min_depth,
                    cfg.max_depth,
                    invalid_mask=invalid,
                    vmin=vmin,
                    vmax=vmax,
                    cmap_name=args.depth_cmap,
                ),
                (cfg.width, cfg.height),
            ),
        )
        save_rgb(
            dirs["result"] / f"{stem}.png",
            fit_rgb_size(
                colorize_depth(
                    pred_np,
                    cfg.min_depth,
                    cfg.max_depth,
                    invalid_mask=invalid,
                    vmin=vmin,
                    vmax=vmax,
                    cmap_name=args.depth_cmap,
                ),
                (cfg.width, cfg.height),
            ),
        )
        shutil.copyfile(dirs["result"] / f"{stem}.png", dirs["pred"] / f"{stem}.png")

        new_item = dict(item)
        new_item.update(
            {
                "event_path": image_path,
                "rgb_path": str(rgb_path) if rgb_path is not None else None,
                "rgb_status": rgb_status,
                "gt_path": target_path,
                "saved_stem": stem,
                "vis_vmin": vmin,
                "vis_vmax": vmax,
                "vis_cmap": args.depth_cmap,
                "vis_percentiles": list(args.depth_percentiles),
                "vis_mode": "turbo_sparse_no_fill",
            }
        )
        if "rmse" not in new_item:
            new_item.update(
                {
                    "rmse": metrics["rmse"],
                    "abs_rel": metrics["abs_rel"],
                    "valid_pixels": metrics["valid_pixels"],
                }
            )
        updated.append(new_item)

    manifest["selection"] = updated
    manifest["depth_visualization"] = {
        "mode": "turbo_sparse_no_fill",
        "percentiles": list(args.depth_percentiles),
        "cmap": args.depth_cmap,
        "invalid_region": "white_sparse_invalid",
        "recolored_from_manifest": True,
    }
    save_json(manifest_path, manifest)
    log(f"[{cfg.display}] recolored {len(updated)} samples to {out_root}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def run_depth(cfg, args, device):
    log(f"[{cfg.display}] loading dataset and model")
    dataset = build_depth_dataset(cfg)
    model = build_depth_model(cfg, device)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    top = []
    scanned = 0
    valid_samples = 0
    start = time.time()
    for index, sample in enumerate(loader):
        if args.max_samples is not None and index >= args.max_samples:
            break
        scanned += 1
        image = sample["image"].to(device, non_blocking=True)
        gt = sample["depth"].to(device, non_blocking=True)
        valid_mask = sample["valid_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            pred = model(image)
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred[:, None], gt.shape[-2:], mode="bilinear", align_corners=True)[:, 0]
        mask = (valid_mask == 1) & (gt >= cfg.min_depth) & (gt <= cfg.max_depth)
        metrics = depth_metrics(pred[0].detach().cpu().numpy(), gt[0].detach().cpu().numpy(), mask[0].detach().cpu().numpy())
        if metrics is None:
            continue
        valid_samples += 1
        image_path = sample["image_path"][0]
        target_key = "disparity_path" if "disparity_path" in sample else "depth_path"
        target_path = sample[target_key][0]
        update_top_candidates(
            top,
            {
                "sort_key": (-metrics["rmse"], -metrics["abs_rel"]),
                "index": index,
                "image_path": image_path,
                "target_path": target_path,
                "metrics": metrics,
                "pred": pred[0].detach().cpu().numpy().astype(np.float32),
                "gt": gt[0].detach().cpu().numpy().astype(np.float32),
                "valid": mask[0].detach().cpu().numpy().astype(bool),
            },
            args.top_k,
        )
        if (index + 1) % 200 == 0:
            log(f"[{cfg.display}] processed {index + 1}/{len(dataset)} samples elapsed={time.time() - start:.1f}s")
    top.sort(key=lambda item: item["sort_key"], reverse=True)
    out_root = Path(args.output_root) / cfg.task_dir / cfg.dataset_dir
    dirs = clean_output_dirs(out_root, clean=not args.no_clean)
    manifest = []
    for rank, item in enumerate(top, start=1):
        stem = safe_stem(item["image_path"], rank)
        event = read_event_rgb(item["image_path"], size=(cfg.width, cfg.height))
        event = black_to_white(event, threshold=args.black_threshold)
        rgb_path, rgb_status = resolve_rgb_path(cfg.key, item["image_path"], cfg.rgb_root)
        invalid = ~item["valid"]
        vmin, vmax = robust_depth_limits(
            item["gt"],
            item["valid"],
            cfg.min_depth,
            cfg.max_depth,
            args.depth_percentiles,
        )
        save_rgb(dirs["event"] / f"{stem}.png", event)
        save_rgb_panel(dirs["rgb"] / f"{stem}.png", rgb_path, (cfg.width, cfg.height))
        save_rgb(
            dirs["gt"] / f"{stem}.png",
            fit_rgb_size(
                colorize_depth(
                    item["gt"],
                    cfg.min_depth,
                    cfg.max_depth,
                    invalid_mask=invalid,
                    vmin=vmin,
                    vmax=vmax,
                    cmap_name=args.depth_cmap,
                ),
                (cfg.width, cfg.height),
            ),
        )
        save_rgb(
            dirs["result"] / f"{stem}.png",
            fit_rgb_size(
                colorize_depth(
                    item["pred"],
                    cfg.min_depth,
                    cfg.max_depth,
                    invalid_mask=invalid,
                    vmin=vmin,
                    vmax=vmax,
                    cmap_name=args.depth_cmap,
                ),
                (cfg.width, cfg.height),
            ),
        )
        shutil.copyfile(dirs["result"] / f"{stem}.png", dirs["pred"] / f"{stem}.png")
        if args.save_raw_depth_npy:
            np.save(dirs["gt"] / f"{stem}.npy", item["gt"])
            np.save(dirs["result"] / f"{stem}.npy", item["pred"])
        manifest.append(
            {
                "rank": rank,
                "index": item["index"],
                "score_name": "rmse",
                "rmse": item["metrics"]["rmse"],
                "abs_rel": item["metrics"]["abs_rel"],
                "valid_pixels": item["metrics"]["valid_pixels"],
                "vis_vmin": vmin,
                "vis_vmax": vmax,
                "vis_cmap": args.depth_cmap,
                "vis_percentiles": list(args.depth_percentiles),
                "vis_mode": "turbo_sparse_no_fill",
                "event_path": item["image_path"],
                "rgb_path": str(rgb_path) if rgb_path is not None else None,
                "rgb_status": rgb_status,
                "gt_path": item["target_path"],
                "saved_stem": stem,
            }
        )
    save_json(
        out_root / "manifest.json",
        {
            "task": "depth",
            "dataset": cfg.display,
            "checkpoint": str(cfg.checkpoint),
            "top_k": args.top_k,
            "scanned_samples": scanned,
            "valid_samples": valid_samples,
            "depth_colormap_min": cfg.min_depth,
            "depth_colormap_max": cfg.max_depth,
            "depth_visualization": {
                "mode": "turbo_sparse_no_fill",
                "percentiles": list(args.depth_percentiles),
                "cmap": args.depth_cmap,
                "invalid_region": "white_sparse_invalid",
            },
            "selection": manifest,
        },
    )
    log(f"[{cfg.display}] saved {len(top)} samples to {out_root}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def attach_rgb_from_manifest(cfg, args):
    out_root = Path(args.output_root) / cfg.task_dir / cfg.dataset_dir
    manifest_path = out_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cannot attach RGB outputs without manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection = manifest.get("selection", [])
    if not selection:
        raise RuntimeError(f"Manifest has no selected samples: {manifest_path}")

    dirs = clean_output_dirs(out_root, clean=False)
    updated = []
    for item in selection:
        event_path = item.get("event_path")
        if not event_path:
            raise KeyError(f"Selected item has no event_path: {item}")
        rgb_path, rgb_status = resolve_rgb_path(cfg.key, event_path, cfg.rgb_root)
        stem = item.get("saved_stem") or safe_stem(event_path, int(item.get("rank", len(updated) + 1)))
        size = (cfg.width, cfg.height)
        save_rgb_panel(dirs["rgb"] / f"{stem}.png", rgb_path, size)
        new_item = dict(item)
        new_item.update(
            {
                "rgb_path": str(rgb_path) if rgb_path is not None else None,
                "rgb_status": rgb_status,
                "rgb_saved_path": str(dirs["rgb"] / f"{stem}.png"),
            }
        )
        updated.append(new_item)

    manifest["selection"] = updated
    manifest["rgb_visualization"] = {
        "mode": "exact_or_nearest_local_rgb",
        "missing_policy": "fail",
    }
    save_json(manifest_path, manifest)
    log(f"[{cfg.display}] attached RGB panels for {len(updated)} samples to {out_root}")


def build_cls_dataset(cfg):
    ns = argparse.Namespace(input_size=256, resize_mode="stretch", swap_red_blue=False)
    val_transform = make_val_transform(ns, cfg.mean, cfg.std)
    dataset = NCaltech101Dataset(
        cfg.data_root,
        cfg.eval_split,
        val_transform,
        exclude_classes=list(cfg.exclude_classes),
    )
    return dataset


@torch.no_grad()
def run_classification(cfg, args, device):
    log(f"[{cfg.display}] loading dataset and model")
    dataset = build_cls_dataset(cfg)
    model = build_cls_model(cfg, dataset.class_names, device)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    top = []
    scanned = 0
    start = time.time()
    for index, (images, labels) in enumerate(loader):
        if args.max_samples is not None and index >= args.max_samples:
            break
        scanned += 1
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(images)
        probs = logits.float().softmax(dim=1)
        conf, pred = probs.max(dim=1)
        label = int(labels.item())
        pred_id = int(pred.item())
        correct = pred_id == label
        image_path, _ = dataset.samples[index]
        update_top_candidates(
            top,
            {
                "sort_key": (1 if correct else 0, float(conf.item())),
                "index": index,
                "image_path": str(image_path),
                "label": label,
                "prediction": pred_id,
                "label_name": dataset.class_names[label],
                "prediction_name": dataset.class_names[pred_id],
                "confidence": float(conf.item()),
                "correct": bool(correct),
            },
            args.top_k,
        )
        if (index + 1) % 200 == 0:
            log(f"[{cfg.display}] processed {index + 1}/{len(dataset)} samples elapsed={time.time() - start:.1f}s")
    top.sort(key=lambda item: item["sort_key"], reverse=True)
    out_root = Path(args.output_root) / cfg.task_dir / cfg.dataset_dir
    dirs = clean_output_dirs(out_root, clean=not args.no_clean)
    manifest = []
    for rank, item in enumerate(top, start=1):
        stem = safe_stem(item["image_path"], rank)
        event = read_event_rgb(item["image_path"], size=(256, 256))
        event = black_to_white(event, threshold=args.black_threshold)
        save_rgb(dirs["event"] / f"{stem}.png", event)
        save_text_card(
            dirs["gt"] / f"{stem}.png",
            f"{cfg.display} GT",
            [
                f"Class: {item['label_name']}",
                f"Class id: {item['label']}",
                f"Sample: {Path(item['image_path']).name}",
            ],
        )
        save_text_card(
            dirs["result"] / f"{stem}.png",
            f"{cfg.display} Prediction",
            [
                f"Pred: {item['prediction_name']}",
                f"Pred id: {item['prediction']}",
                f"Confidence: {item['confidence']:.6f}",
                f"Correct: {item['correct']}",
            ],
        )
        shutil.copyfile(dirs["result"] / f"{stem}.png", dirs["pred"] / f"{stem}.png")
        manifest.append(
            {
                "rank": rank,
                "index": item["index"],
                "score_name": "correct_then_confidence",
                "confidence": item["confidence"],
                "correct": item["correct"],
                "event_path": item["image_path"],
                "gt_label": item["label_name"],
                "pred_label": item["prediction_name"],
                "saved_stem": stem,
            }
        )
    save_json(
        out_root / "manifest.json",
        {
            "task": "classification",
            "dataset": cfg.display,
            "checkpoint": str(cfg.checkpoint),
            "top_k": args.top_k,
            "scanned_samples": scanned,
            "selection": manifest,
        },
    )
    log(f"[{cfg.display}] saved {len(top)} samples to {out_root}")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def validate_paths(selected):
    for cfg in selected:
        paths = [cfg.checkpoint]
        for attr in ("event_root", "label_root", "test_file", "data_root", "rgb_root"):
            value = getattr(cfg, attr, None)
            if value is not None:
                paths.append(value)
        for path in paths:
            if not Path(path).exists():
                raise FileNotFoundError(f"Required path does not exist for {cfg.key}: {path}")


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")

    selected = []
    for key in args.datasets:
        if key in SEG_CONFIGS and "segmentation" in args.tasks:
            selected.append(SEG_CONFIGS[key])
        elif key in DEPTH_CONFIGS and "depth" in args.tasks:
            selected.append(DEPTH_CONFIGS[key])
        elif key in CLS_CONFIGS and "classification" in args.tasks:
            selected.append(CLS_CONFIGS[key])
    validate_paths(selected)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    save_json(
        Path(args.output_root) / "run_config.json",
        {
            "output_root": args.output_root,
            "device": str(device),
            "top_k": args.top_k,
            "max_samples": args.max_samples,
            "tasks": args.tasks,
            "datasets": args.datasets,
            "selected": [cfg.key for cfg in selected],
        },
    )

    log(f"start output_root={args.output_root} device={device} selected={[cfg.key for cfg in selected]}")
    if args.attach_rgb_from_manifest:
        for cfg in selected:
            attach_rgb_from_manifest(cfg, args)
        log("done")
        return
    for cfg in selected:
        if isinstance(cfg, SegConfig):
            run_segmentation(cfg, args, device)
        elif isinstance(cfg, DepthConfig):
            if args.depth_recolor_from_manifest:
                run_depth_recolor_from_manifest(cfg, args, device)
            else:
                run_depth(cfg, args, device)
        elif isinstance(cfg, ClsConfig):
            run_classification(cfg, args, device)
        else:
            raise TypeError(type(cfg))
    log("done")


if __name__ == "__main__":
    main()
