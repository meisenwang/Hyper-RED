import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassConfusionMatrix

from HperRED.dataset import DSEC_SEG_EOMT_TEST
from HperRED.downstream.criterion import MetricsSemseg_EoMT, summarize_ess_confusion
from HperRED.downstream.eomt_transfer_utils import move_targets_to_device, targets_to_per_pixel
from HperRED.downstream.transfer_dsec_eomt import (
    DEFAULT_EVENT_ROOT,
    DEFAULT_LABEL_ROOT,
    DEFAULT_OUTPUT_ROOT,
    DSEC_CLASS_NAMES,
    build_segmentor,
    collate_eomt,
)
from HperRED.models import to_per_pixel_logits_semantic
from HperRED.downstream.segmentation_protocols import segmentation_defaults
from HperRED.paths import VFM_BEST_ROOT, default_checkpoint


def evaluate(args):
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    is_full_checkpoint = isinstance(checkpoint, dict) and "model" in checkpoint
    arch = args.arch or (checkpoint.get("arch", "vits16") if is_full_checkpoint else "vits16")
    load_eomt_decoder = bool(checkpoint.get("load_eomt_decoder", False)) if is_full_checkpoint else False
    num_blocks = args.num_blocks
    if num_blocks is None and is_full_checkpoint:
        num_blocks = checkpoint.get("num_blocks")

    segmentor, _, _ = build_segmentor(
        arch=arch,
        h=args.height // 16,
        w=args.width // 16,
        load_pretrained=False,
        num_blocks=num_blocks,
    )
    state_dict = checkpoint["model"] if is_full_checkpoint else checkpoint
    segmentor.load_state_dict(state_dict, strict=True)
    segmentor.to(device)
    segmentor.eval()

    dataset_val = DSEC_SEG_EOMT_TEST(
        split="test",
        event_root=args.event_root,
        label_root=args.label_root,
        W=args.width,
        H=args.height,
        skip_first_per_sequence=args.skip_first_per_sequence,
    )
    dataloader_val = torch.utils.data.DataLoader(
        dataset=dataset_val,
        batch_size=1,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=False,
        collate_fn=collate_eomt,
        persistent_workers=args.num_workers > 0,
    )

    ess_metric = MulticlassConfusionMatrix(num_classes=11, ignore_index=255, validate_args=False).to(device)
    eomt_metric_fun = MetricsSemseg_EoMT(num_classes=11, ignore_label=255)
    eomt_metric_fun.metrics.to(device)

    with torch.no_grad():
        eomt_metric_fun.metrics.reset()
        for index, (events, targets) in enumerate(dataloader_val, start=1):
            events = events.to(device, non_blocking=True)
            targets = move_targets_to_device(targets, device)
            seg_masks = targets_to_per_pixel(targets, ignore_index=255)

            mask_queries_logits, class_queries_logits = segmentor(events)
            mask_queries_logits = F.interpolate(
                mask_queries_logits,
                events.shape[-2:],
                mode="bilinear",
            )
            predicts = to_per_pixel_logits_semantic(
                mask_queries_logits,
                class_queries_logits,
            ).argmax(dim=1)

            ess_metric.update(predicts.reshape(-1), seg_masks.reshape(-1))
            eomt_metric_fun.update_metrics_semantic(predicts, targets)

            if args.progress_every > 0 and index % args.progress_every == 0:
                print(f"[eval] processed {index}/{len(dataloader_val)}")

    ess_summary = summarize_ess_confusion(ess_metric.compute(), DSEC_CLASS_NAMES)
    eomt_iou_tensor = eomt_metric_fun.metrics.compute()
    eomt_iou_per_class = [float(iou * 100) for iou in eomt_iou_tensor]
    result = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint.get("epoch") if is_full_checkpoint else None,
        "checkpoint_saved_miou": checkpoint.get("miou") if is_full_checkpoint else None,
        "checkpoint_best_miou": checkpoint.get("best_miou") if is_full_checkpoint else None,
        "arch": arch,
        "num_blocks": num_blocks,
        "load_eomt_decoder": load_eomt_decoder,
        "event_root": args.event_root,
        "label_root": args.label_root,
        "skip_first_per_sequence": args.skip_first_per_sequence,
        "eval_hflip_tta": False,
        "num_samples": len(dataset_val),
        "ess_miou": float(ess_summary["mean_iou"]),
        "ess_acc": float(ess_summary["acc"]),
        "ess_iou_per_class": [float(ess_summary[name]) for name in DSEC_CLASS_NAMES],
        "eomt_miou": float(eomt_iou_tensor.mean() * 100),
        "eomt_iou_per_class": eomt_iou_per_class,
    }
    print("[DSEC eval protocol comparison]")
    print(json.dumps(result, indent=2))
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--arch", default=None, choices=[None, "vits16", "vitb16", "vitl16"])
    parser.add_argument("--num-blocks", type=int, default=None)
    parser.add_argument("--event-root", default=DEFAULT_EVENT_ROOT)
    parser.add_argument("--label-root", default=DEFAULT_LABEL_ROOT)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=440)
    parser.add_argument("--skip-first-per-sequence", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--progress-every", type=int, default=200)
    args = parser.parse_args(argv)
    if args.checkpoint is None:
        arch = args.arch or "vits16"
        released = VFM_BEST_ROOT / "seg" / "dsec" / f"best_{arch[:-2]}" / "checkpoints" / "best.pth"
        run_name = segmentation_defaults("dsec", arch)["experiment_id"]
        trained = Path(DEFAULT_OUTPUT_ROOT) / run_name / "checkpoints" / "best.pth"
        args.checkpoint = str(default_checkpoint(released, trained))
    return args


if __name__ == "__main__":
    evaluate(parse_args())
