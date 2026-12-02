import argparse
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchmetrics.classification import MulticlassConfusionMatrix
from torch.nn.parallel import DistributedDataParallel as DDP

from HperRED.dataset import DSEC_SEG_EOMT_TEST, DSEC_SEG_EOMT_TRAIN
from HperRED.distributed import launch_workers
from HperRED.downstream.criterion import MetricsSemseg_EoMT, SegmentLoss_MOET, summarize_ess_confusion
from HperRED.downstream.eomt_transfer_utils import move_targets_to_device, targets_to_per_pixel
from HperRED.downstream.segmentation_protocols import (
    configure_trainable_parameters,
    make_parameter_groups,
    segmentation_defaults,
    fill_segmentation_args,
)
from HperRED.models import (
    EoMT_ViTB,
    EoMT_ViTL,
    EoMT_ViTS,
    load_event_encoder_weight,
    to_per_pixel_logits_semantic,
)
from HperRED.paths import DEFAULT_EVENT_WEIGHTS, DOWNSTREAM_DATA_ROOT, VFM_ROOT


DEFAULT_EVENT_ROOT = str(DOWNSTREAM_DATA_ROOT / "dsec-seg" / "event_repr_center50")
DEFAULT_LABEL_ROOT = str(DOWNSTREAM_DATA_ROOT / "dsec-seg" / "labels")
DEFAULT_OUTPUT_ROOT = str(VFM_ROOT / "downstream" / "seg" / "dsec")
DSEC_CLASS_NAMES = [
    "sky",
    "building",
    "fence",
    "person",
    "pole",
    "road",
    "sidewalk",
    "vegetation",
    "car",
    "wall",
    "traffic sign",
]


def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def collate_eomt(batch):
    events, targets = zip(*batch)
    return torch.stack(events, dim=0), list(targets)


def rank0_log(message, log_file, local_rank):
    if local_rank != 0:
        return
    print(message)
    with open(log_file, "a") as f:
        f.write(message + "\n")


def build_segmentor(
    arch,
    h,
    w,
    num_blocks=None,
    load_pretrained=True,
):
    segmentor_kwargs = {"load_pretrained": load_pretrained}
    if num_blocks is not None:
        segmentor_kwargs["num_blocks"] = num_blocks

    if arch == "vits16":
        return (
            EoMT_ViTS(
                h=h,
                w=w,
                num_classes=11,
                **segmentor_kwargs,
            ),
            12,
            "EoMT_ViTS",
        )
    if arch == "vitb16":
        return (
            EoMT_ViTB(
                h=h,
                w=w,
                num_classes=11,
                **segmentor_kwargs,
            ),
            12,
            "EoMT_ViTB",
        )
    if arch == "vitl16":
        return (
            EoMT_ViTL(
                h=h,
                w=w,
                num_classes=11,
                **segmentor_kwargs,
            ),
            24,
            "EoMT_ViTL",
        )
    raise ValueError(f"Unsupported arch: {arch}")


def reduce_eomt_confusion(eomt_metric_fun, device):
    confusion = eomt_metric_fun.metrics.confmat.to(device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
    eomt_metric_fun.metrics.confmat = confusion



def transfer(
    experiment_id=None,
    epoch_num=None,
    batch_size=12,
    event_weight=None,
    resume_checkpoint=None,
    arch="vits16",
    encoder_lr=None,
    decoder_lr=None,
    grad_clip_norm=0.1,
    weight_decay=None,
    scheduler_gamma=None,
    scheduler_epoch=None,
    event_root=DEFAULT_EVENT_ROOT,
    label_root=DEFAULT_LABEL_ROOT,
    output_root=DEFAULT_OUTPUT_ROOT,
    W=640,
    H=440,
    num_workers=4,
    skip_first_per_sequence=3,
    num_blocks=4,
    mask_coefficient=5.0,
    dice_coefficient=5.0,
    class_coefficient=2.0,
    no_object_coefficient=0.1,
    num_points=12544,
    oversample_ratio=3.0,
    importance_sample_ratio=0.75,
    seed=None,
):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    defaults = segmentation_defaults("dsec", arch)
    if experiment_id is None:
        experiment_id = defaults["experiment_id"]
    if scheduler_gamma is None:
        scheduler_gamma = defaults["scheduler_gamma"]
    if scheduler_epoch is None:
        scheduler_epoch = defaults["scheduler_epoch"]
    if seed is None:
        seed = defaults["seed"]
    epoch_num = defaults["epoch_num"] if epoch_num is None else epoch_num
    encoder_lr = defaults["encoder_lr"] if encoder_lr is None else encoder_lr
    decoder_lr = defaults["decoder_lr"] if decoder_lr is None else decoder_lr
    weight_decay = defaults["weight_decay"] if weight_decay is None else weight_decay
    dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    process_seed = None if seed is None else int(seed) + global_rank
    if process_seed is not None:
        seed_everything(process_seed)
    if batch_size % world_size != 0:
        raise ValueError(
            f"Paper batch_size={batch_size} is treated as global batch size, "
            f"but it is not divisible by world_size={world_size}."
        )
    batch_size_per_gpu = batch_size // world_size

    project_dir = Path(output_root) / experiment_id
    checkpoint_dir = project_dir / "checkpoints"
    if local_rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    log_file = project_dir / "train.log"

    if event_weight is None:
        if arch not in DEFAULT_EVENT_WEIGHTS:
            raise ValueError(f"No default event encoder checkpoint for arch={arch}. Pass event_weight explicitly.")
        event_weight = str(DEFAULT_EVENT_WEIGHTS[arch])

    if local_rank == 0:
        rank0_log(f"[config] experiment_id={experiment_id}", log_file, local_rank)
        rank0_log(f"[config] arch={arch}", log_file, local_rank)
        rank0_log(f"[config] event_weight={event_weight}", log_file, local_rank)
        if resume_checkpoint is not None:
            rank0_log(f"[config] resume_checkpoint={resume_checkpoint}", log_file, local_rank)
        rank0_log("[config] eval_protocol=both", log_file, local_rank)
        rank0_log(f"[config] event_root={event_root}", log_file, local_rank)
        rank0_log(f"[config] label_root={label_root}", log_file, local_rank)
        rank0_log(f"[config] skip_first_per_sequence={skip_first_per_sequence}", log_file, local_rank)
        rank0_log(f"[config] size={W}x{H}, patch_grid={W // 16}x{H // 16}", log_file, local_rank)
        rank0_log(f"[config] global batch size={batch_size}, per-GPU batch size={batch_size_per_gpu}", log_file, local_rank)
        rank0_log(
            f"[config] epochs={epoch_num}, encoder_lr={encoder_lr}, decoder_lr={decoder_lr}, "
            f"weight_decay={weight_decay}, scheduler=exponential, gamma={scheduler_gamma}, "
            f"scheduler_epoch={scheduler_epoch}, grad_clip_norm={grad_clip_norm}",
            log_file,
            local_rank,
        )
        rank0_log(
            f"[config] loss_coefficients mask={mask_coefficient}, dice={dice_coefficient}, "
            f"class={class_coefficient}, no_object={no_object_coefficient}, num_points={num_points}, "
            f"oversample_ratio={oversample_ratio}, importance_sample_ratio={importance_sample_ratio}",
            log_file,
            local_rank,
        )
        rank0_log(
            f"[config] base_seed={seed}, process_seed={process_seed}",
            log_file,
            local_rank,
        )

    dataset_train = DSEC_SEG_EOMT_TRAIN(
        split="train",
        event_root=event_root,
        label_root=label_root,
        W=W,
        H=H,
        skip_first_per_sequence=skip_first_per_sequence,
    )
    train_samples = len(dataset_train)
    dataset_val = DSEC_SEG_EOMT_TEST(
        split="test",
        event_root=event_root,
        label_root=label_root,
        W=W,
        H=H,
        skip_first_per_sequence=skip_first_per_sequence,
    )
    if local_rank == 0:
        rank0_log(
            f"[config] train_samples={train_samples}",
            log_file,
            local_rank,
        )
    sampler_train = torch.utils.data.distributed.DistributedSampler(
        dataset_train,
        shuffle=True,
        seed=0 if seed is None else seed,
    )
    sampler_val = torch.utils.data.distributed.DistributedSampler(
        dataset_val,
        shuffle=False,
        seed=0 if seed is None else seed,
    )
    dataloader_train = torch.utils.data.DataLoader(
        dataset=dataset_train,
        batch_size=batch_size_per_gpu,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler_train,
        collate_fn=collate_eomt,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if process_seed is not None else None,
        generator=build_generator(process_seed) if process_seed is not None else None,
    )
    val_num_workers = max(1, num_workers // 2)
    dataloader_val = torch.utils.data.DataLoader(
        dataset=dataset_val,
        batch_size=1,
        num_workers=val_num_workers,
        pin_memory=True,
        sampler=sampler_val,
        collate_fn=collate_eomt,
        persistent_workers=val_num_workers > 0,
        worker_init_fn=seed_worker if process_seed is not None else None,
        generator=build_generator(process_seed + 1000) if process_seed is not None else None,
    )

    segmentor, backbone_depth, checkpoint_prefix = build_segmentor(
        arch=arch,
        h=H // 16,
        w=W // 16,
        num_blocks=num_blocks,
    )
    effective_num_blocks = segmentor.num_blocks
    if local_rank == 0:
        rank0_log(f"[config] num_blocks={effective_num_blocks}", log_file, local_rank)

    train_param_names = configure_trainable_parameters(segmentor, backbone_depth)
    param_dicts = make_parameter_groups(segmentor, train_param_names, encoder_lr, decoder_lr)

    segmentor = segmentor.to(device)
    segmentor = DDP(segmentor, device_ids=[local_rank], output_device=local_rank)
    matched, skipped = load_event_encoder_weight(segmentor, event_weight, strict=True)
    if local_rank == 0:
        rank0_log(f"[load] event encoder matched={matched}, skipped={len(skipped)}", log_file, local_rank)
    if local_rank == 0:
        rank0_log(
            "[params] trained=%d embed=%d backbone=%d head=%d"
            % (
                sum(len(names) for names in train_param_names.values()),
                len(train_param_names["embed"]),
                len(train_param_names["backbone"]),
                len(train_param_names["head"]),
            ),
            log_file,
            local_rank,
        )

    optimizer = torch.optim.AdamW(param_dicts, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=scheduler_gamma)
    loss_fun = SegmentLoss_MOET(
        num_classes=11,
        ignore_index=255,
        mask_coefficient=mask_coefficient,
        dice_coefficient=dice_coefficient,
        class_coefficient=class_coefficient,
        no_object_coefficient=no_object_coefficient,
        num_points=num_points,
        oversample_ratio=oversample_ratio,
        importance_sample_ratio=importance_sample_ratio,
    )
    ess_metric = MulticlassConfusionMatrix(num_classes=11, ignore_index=255, validate_args=False).to(device)
    eomt_metric_fun = MetricsSemseg_EoMT(num_classes=11, ignore_label=255)

    iteration = 1
    best_miou = float("-inf")
    best_epoch = 0
    start_epoch = 0
    if resume_checkpoint is not None:
        resume_path = Path(resume_checkpoint).expanduser()
        checkpoint = torch.load(resume_path, map_location="cpu")
        required = {"model", "optimizer", "scheduler", "epoch", "iteration", "best_miou", "best_epoch"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            missing = sorted(required - set(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
            raise RuntimeError(f"DSEC resume checkpoint is incomplete; missing fields: {missing}")
        segmentor.module.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"])
        iteration = int(checkpoint["iteration"])
        best_miou = float(checkpoint["best_miou"])
        best_epoch = int(checkpoint["best_epoch"])
        if start_epoch > 0 and start_epoch % scheduler_epoch == 0:
            scheduler.step()
        if local_rank == 0:
            rank0_log(
                "[resume] loaded downstream checkpoint %s; start_epoch=%d, iteration=%d, best_miou=%.4f, best_epoch=%d"
                % (resume_path, start_epoch, iteration, best_miou, best_epoch),
                log_file,
                local_rank,
            )
            if start_epoch > 0 and start_epoch % scheduler_epoch == 0:
                rank0_log(
                    "[resume] advanced scheduler once after epoch %d boundary; lr=%s"
                    % (start_epoch, [group["lr"] for group in optimizer.param_groups]),
                    log_file,
                    local_rank,
                )
        dist.barrier()

    if start_epoch >= epoch_num:
        if local_rank == 0:
            rank0_log(
                "[done] resume checkpoint epoch %d already reaches target epoch_num=%d; best_miou=%.4f"
                % (start_epoch, epoch_num, best_miou),
                log_file,
                local_rank,
            )
        dist.destroy_process_group()
        return

    for epoch in range(start_epoch, epoch_num):
        sampler_train.set_epoch(epoch)
        segmentor.train()
        for events, targets in dataloader_train:
            events = events.to(device, non_blocking=True)
            targets = move_targets_to_device(targets, device)

            optimizer.zero_grad(set_to_none=True)
            mask_queries_logits, class_queries_logits = segmentor(events)
            loss, loss_masks, loss_dice, loss_cross_entropy = loss_fun(
                mask_queries_logits,
                class_queries_logits,
                targets=targets,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(segmentor.parameters(), grad_clip_norm)
            optimizer.step()

            if iteration % 10 == 1:
                rank0_log(
                    "[Train: %d], [Iteration: %d], Segment Loss: %.4f, Mask Loss: %.4f, Dice Loss: %.4f, CE Loss: %.4f"
                    % (epoch + 1, iteration, loss.item(), loss_masks.item(), loss_dice.item(), loss_cross_entropy.item()),
                    log_file,
                    local_rank,
                )
            iteration += 1

        with torch.no_grad():
            segmentor.eval()
            ess_metric.reset()
            eomt_metric_fun.metrics.reset()
            eomt_metric_fun.metrics.to(device)
            for events, targets in dataloader_val:
                events = events.to(device, non_blocking=True)
                targets = move_targets_to_device(targets, device)
                seg_masks = targets_to_per_pixel(targets, ignore_index=255)

                mask_queries_logits, class_queries_logits = segmentor(events)
                mask_queries_logits = F.interpolate(mask_queries_logits, events.shape[-2:], mode="bilinear")
                predicts = to_per_pixel_logits_semantic(mask_queries_logits, class_queries_logits).argmax(dim=1)
                ess_metric.update(predicts.reshape(-1), seg_masks.reshape(-1))
                eomt_metric_fun.update_metrics_semantic(predicts, targets)

        ess_confusion = ess_metric.compute()
        reduce_eomt_confusion(eomt_metric_fun, device)
        if local_rank == 0:
            metrics_semseg = summarize_ess_confusion(ess_confusion, DSEC_CLASS_NAMES)
            ess_miou = float(metrics_semseg["mean_iou"])
            ess_iou_per_class = [
                float(metrics_semseg[class_name])
                for class_name in DSEC_CLASS_NAMES
            ]
            rank0_log(
                "[Val: %d], [Iteration: %d], ESS-Metrics:%s"
                % (epoch + 1, iteration, str(metrics_semseg)),
                log_file,
                local_rank,
            )
            eomt_iou_tensor = eomt_metric_fun.metrics.compute()
            eomt_miou = float(eomt_iou_tensor.mean() * 100)
            eomt_iou_per_class = [float(iou * 100) for iou in eomt_iou_tensor]
            rank0_log(
                "[Val: %d], [Iteration: %d], EoMT-Metrics:  miou:%s  iou_per_class:%s"
                % (epoch + 1, iteration, str(eomt_miou), str(eomt_iou_per_class)),
                log_file,
                local_rank,
            )

            rank0_log(
                "[Val: %d], [Iteration: %d], mIoU: %.4f, eval_protocol=both, "
                "ESS_mIoU: %.4f, EoMT_mIoU: %.4f, IoU per class: %s"
                % (
                    epoch + 1,
                    iteration,
                    ess_miou,
                    ess_miou,
                    eomt_miou,
                    [round(v, 4) for v in ess_iou_per_class],
                ),
                log_file,
                local_rank,
            )

            improved = ess_miou > best_miou
            if improved:
                best_miou = ess_miou
                best_epoch = epoch + 1
            epochs_since_best = 0 if best_epoch <= 0 else (epoch + 1) - best_epoch
            state = {
                "epoch": epoch + 1,
                "iteration": iteration,
                "model": segmentor.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "miou": ess_miou,
                "ess_miou": ess_miou,
                "eomt_miou": eomt_miou,
                "best_miou": best_miou,
                "best_epoch": best_epoch,
                "epochs_since_best": epochs_since_best,
                "event_weight": event_weight,
                "load_eomt_decoder": False,
                "arch": arch,
                "num_blocks": effective_num_blocks,
                "checkpoint_prefix": checkpoint_prefix,
                "eval_protocol": "both",
                "seed": seed,
                "downstream_protocol": {
                    "name": "full",
                    "tag": "full",
                    "freeze_encoder": False,
                    "train_samples": train_samples,
                },
                "loss_coefficients": {
                    "mask": mask_coefficient,
                    "dice": dice_coefficient,
                    "class": class_coefficient,
                    "no_object": no_object_coefficient,
                    "num_points": num_points,
                    "oversample_ratio": oversample_ratio,
                    "importance_sample_ratio": importance_sample_ratio,
                },
            }
            torch.save(state, checkpoint_dir / "last.pth")
            if improved:
                torch.save(state, checkpoint_dir / "best.pth")
                torch.save(segmentor.module.state_dict(), checkpoint_dir / f"{checkpoint_prefix}_best_model_only.pth")
                rank0_log("[save] best updated: %.4f" % best_miou, log_file, local_rank)
        if (epoch + 1) % scheduler_epoch == 0:
            scheduler.step()
        dist.barrier()

    if local_rank == 0:
        rank0_log("[done] best_miou=%.4f" % best_miou, log_file, local_rank)
    dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--event-weight", default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=4,
        help="Number of final ViT blocks that receive EoMT query tokens.",
    )
    parser.add_argument("--arch", default="vits16", choices=["vits16", "vitb16", "vitl16"])
    parser.add_argument("--protocol", choices=["full"], default="full", help="Full fine-tuning.")
    parser.add_argument("--epoch-num", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=None)
    parser.add_argument("--scheduler-epoch", type=int, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=0.1)
    parser.add_argument("--event-root", default=DEFAULT_EVENT_ROOT)
    parser.add_argument("--label-root", default=DEFAULT_LABEL_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=440)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-first-per-sequence", type=int, default=3)
    parser.add_argument("--mask-coefficient", type=float, default=5.0)
    parser.add_argument("--dice-coefficient", type=float, default=5.0)
    parser.add_argument("--class-coefficient", type=float, default=2.0)
    parser.add_argument("--no-object-coefficient", type=float, default=0.1)
    parser.add_argument("--num-points", type=int, default=12544)
    parser.add_argument("--oversample-ratio", type=float, default=3.0)
    parser.add_argument("--importance-sample-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=None)
    args = fill_segmentation_args(parser.parse_args(argv), "dsec")
    if args.event_weight is None:
        args.event_weight = str(DEFAULT_EVENT_WEIGHTS[args.arch])
    return args


if __name__ == "__main__":
    args = parse_args()
    launch_workers(__file__, args.world_size)
    transfer(
        experiment_id=args.experiment_id,
        epoch_num=args.epoch_num,
        batch_size=args.batch_size,
        event_weight=args.event_weight,
        resume_checkpoint=args.resume_checkpoint,
        arch=args.arch,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        grad_clip_norm=args.grad_clip_norm,
        weight_decay=args.weight_decay,
        scheduler_gamma=args.scheduler_gamma,
        scheduler_epoch=args.scheduler_epoch,
        event_root=args.event_root,
        label_root=args.label_root,
        output_root=args.output_root,
        W=args.width,
        H=args.height,
        num_workers=args.num_workers,
        skip_first_per_sequence=args.skip_first_per_sequence,
        num_blocks=args.num_blocks,
        mask_coefficient=args.mask_coefficient,
        dice_coefficient=args.dice_coefficient,
        class_coefficient=args.class_coefficient,
        no_object_coefficient=args.no_object_coefficient,
        num_points=args.num_points,
        oversample_ratio=args.oversample_ratio,
        importance_sample_ratio=args.importance_sample_ratio,
        seed=args.seed,
    )
