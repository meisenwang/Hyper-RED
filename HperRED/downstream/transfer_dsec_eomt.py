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
from torch.utils.data import Dataset
from torch.nn.parallel import DistributedDataParallel as DDP

from HperRED.dataset import DSEC_SEG_EOMT_TEST, DSEC_SEG_EOMT_TRAIN
from HperRED.downstream.criterion import MetricsSemseg_EoMT, MetricsSemseg_ESS, SegmentLoss_MOET
from HperRED.downstream.eomt_transfer_utils import move_targets_to_device, targets_to_per_pixel
from HperRED.downstream.segmentation_protocols import (
    configure_trainable_parameters,
    make_parameter_groups,
    resolve_segmentation_protocol,
)
from HperRED.models import (
    DEFAULT_EOMT_WEIGHTS,
    EoMT_ViTB,
    EoMT_ViTL,
    EoMT_ViTS,
    load_event_encoder_weight,
    to_per_pixel_logits_semantic,
)
from HperRED.paths import DOWNSTREAM_DATA_ROOT, VFM_BEST_ROOT, VFM_ROOT


DEFAULT_EVENT_WEIGHTS = {
    "vits16": str(
        VFM_BEST_ROOT
        / "pretraining/vits16_hypergraph_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus3456"
        / "checkpoints/vits16_Event_Encoder_EP10.pth"
    ),
    "vitb16": str(
        VFM_BEST_ROOT
        / "pretraining/vitb16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto"
        / "checkpoints/vitb16_Event_Encoder_EP12.pth"
    ),
    "vitl16": str(
        VFM_BEST_ROOT
        / "pretraining/vitl16_hg_simple_criterion2_lh2p0_noresp_ep15_bs3x4_gpus4auto"
        / "checkpoints/vitl16_Event_Encoder_EP13.pth"
    ),
}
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


class RepeatDataset(Dataset):
    def __init__(self, dataset, repeat_factor):
        self.dataset = dataset
        self.repeat_factor = int(repeat_factor)
        if self.repeat_factor < 1:
            raise ValueError(f"repeat_factor must be >= 1, got {repeat_factor}")

    def __len__(self):
        return len(self.dataset) * self.repeat_factor

    def __getitem__(self, index):
        return self.dataset[index % len(self.dataset)]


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
    eomt_weight,
    load_eomt_decoder=False,
    num_blocks=None,
):
    segmentor_kwargs = {}
    if num_blocks is not None:
        segmentor_kwargs["num_blocks"] = num_blocks

    if arch == "vits16":
        return (
            EoMT_ViTS(
                h=h,
                w=w,
                num_classes=11,
                eomt_weight=eomt_weight,
                load_eomt_decoder=load_eomt_decoder,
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
                eomt_weight=eomt_weight,
                load_eomt_decoder=load_eomt_decoder,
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
                eomt_weight=eomt_weight,
                load_eomt_decoder=load_eomt_decoder,
                **segmentor_kwargs,
            ),
            24,
            "EoMT_ViTL",
        )
    raise ValueError(f"Unsupported arch: {arch}")


def reduce_confusion(metrics_fun, device):
    if metrics_fun.metrics_acc is None:
        metrics_fun.metrics_acc = torch.zeros(
            (metrics_fun.num_classes, metrics_fun.num_classes),
            dtype=torch.long,
        )
    confusion = metrics_fun.metrics_acc.to(device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
    metrics_fun.metrics_acc = confusion.cpu()


def reduce_eomt_confusion(eomt_metric_fun, device):
    confusion = eomt_metric_fun.metrics.confmat.to(device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
    eomt_metric_fun.metrics.confmat = confusion


def _flip_target_horizontal(target):
    flipped = dict(target)
    if "masks" in flipped and torch.is_tensor(flipped["masks"]):
        flipped["masks"] = torch.flip(flipped["masks"], dims=[-1])
    if "seg_masks" in flipped and torch.is_tensor(flipped["seg_masks"]):
        flipped["seg_masks"] = torch.flip(flipped["seg_masks"], dims=[-1])
    return flipped


def _maybe_train_hflip(events, targets, train_hflip_prob):
    if train_hflip_prob <= 0.0:
        return events, targets
    flip_mask = torch.rand(events.shape[0], device=events.device) < train_hflip_prob
    if not bool(flip_mask.any().item()):
        return events, targets

    events = events.clone()
    events[flip_mask] = torch.flip(events[flip_mask], dims=[-1])
    if isinstance(targets, list):
        targets = [
            _flip_target_horizontal(target) if bool(flip_mask[index].item()) else target
            for index, target in enumerate(targets)
        ]
    return events, targets


def _forward_with_optional_hflip_tta(segmentor, events, eval_hflip_tta):
    mask_queries_logits, class_queries_logits = segmentor(events)
    if not eval_hflip_tta:
        return mask_queries_logits, class_queries_logits

    flipped_events = torch.flip(events, dims=[-1])
    flipped_mask_logits, flipped_class_logits = segmentor(flipped_events)
    flipped_mask_logits = torch.flip(flipped_mask_logits, dims=[-1])
    mask_queries_logits = 0.5 * (mask_queries_logits + flipped_mask_logits)
    class_queries_logits = 0.5 * (class_queries_logits + flipped_class_logits)
    return mask_queries_logits, class_queries_logits


def _parse_class_weights(class_weights):
    if class_weights is None:
        return None
    values = [float(item) for item in str(class_weights).split(",") if item.strip()]
    if len(values) != len(DSEC_CLASS_NAMES):
        raise ValueError(
            f"--class-weights expects {len(DSEC_CLASS_NAMES)} comma-separated values, got {len(values)}"
        )
    return values


def transfer(
    experiment_id,
    epoch_num=None,
    batch_size=12,
    event_weight=None,
    resume_checkpoint=None,
    init_model_checkpoint=None,
    eomt_weight=None,
    arch="vits16",
    encoder_lr=None,
    decoder_lr=None,
    grad_clip_norm=0.1,
    weight_decay=None,
    scheduler_gamma=0.9,
    scheduler_epoch=5,
    event_root=DEFAULT_EVENT_ROOT,
    label_root=DEFAULT_LABEL_ROOT,
    output_root=DEFAULT_OUTPUT_ROOT,
    W=640,
    H=440,
    num_workers=4,
    skip_first_per_sequence=3,
    load_eomt_decoder=False,
    num_blocks=None,
    eval_protocol="ess",
    mask_coefficient=5.0,
    dice_coefficient=5.0,
    class_coefficient=2.0,
    no_object_coefficient=0.1,
    class_weights=None,
    num_points=12544,
    oversample_ratio=3.0,
    importance_sample_ratio=0.75,
    train_hflip_prob=0.0,
    eval_hflip_tta=False,
    train_repeat_factor=1,
    seed=0,
    protocol="full",
    early_stop_patience=None,
):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    protocol_cfg = resolve_segmentation_protocol(
        "dsec",
        protocol=protocol,
        epoch_num=epoch_num,
        encoder_lr=encoder_lr,
        decoder_lr=decoder_lr,
        weight_decay=weight_decay,
    )
    epoch_num = protocol_cfg.epoch_num
    encoder_lr = protocol_cfg.encoder_lr
    decoder_lr = protocol_cfg.decoder_lr
    weight_decay = protocol_cfg.weight_decay
    if early_stop_patience is not None and early_stop_patience <= 0:
        early_stop_patience = None
    train_repeat_factor = int(train_repeat_factor)
    if train_repeat_factor < 1:
        raise ValueError(f"train_repeat_factor must be >= 1, got {train_repeat_factor}")
    seed = int(seed)

    dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    process_seed = seed + global_rank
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
        event_weight = DEFAULT_EVENT_WEIGHTS[arch]
    if eomt_weight is None:
        eomt_weight = str(DEFAULT_EOMT_WEIGHTS[arch])

    if local_rank == 0:
        rank0_log(f"[config] experiment_id={experiment_id}", log_file, local_rank)
        rank0_log(f"[config] arch={arch}", log_file, local_rank)
        rank0_log(f"[config] event_weight={event_weight}", log_file, local_rank)
        if resume_checkpoint is not None:
            rank0_log(f"[config] resume_checkpoint={resume_checkpoint}", log_file, local_rank)
        if init_model_checkpoint is not None:
            rank0_log(f"[config] init_model_checkpoint={init_model_checkpoint}", log_file, local_rank)
        rank0_log(f"[config] load_eomt_decoder={load_eomt_decoder}", log_file, local_rank)
        if load_eomt_decoder:
            rank0_log(f"[config] eomt_weight={eomt_weight}", log_file, local_rank)
        rank0_log(
            f"[config] downstream_protocol={protocol_cfg.tag}, "
            f"freeze_encoder={protocol_cfg.freeze_encoder}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] eval_protocol={eval_protocol}", log_file, local_rank)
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
        rank0_log(f"[config] class_weights={class_weights if class_weights is not None else 'none'}", log_file, local_rank)
        rank0_log(
            f"[config] augment train_hflip_prob={train_hflip_prob}, eval_hflip_tta={eval_hflip_tta}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] train_repeat_factor={train_repeat_factor}", log_file, local_rank)
        rank0_log(
            f"[config] base_seed={seed}, process_seed=base_seed+global_rank",
            log_file,
            local_rank,
        )
        rank0_log(
            f"[config] early_stop_patience={early_stop_patience if early_stop_patience is not None else 'disabled'}",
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
    if train_repeat_factor > 1:
        dataset_train = RepeatDataset(dataset_train, train_repeat_factor)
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
            f"[config] train_samples={train_samples}, effective_train_samples={len(dataset_train)}",
            log_file,
            local_rank,
        )
    sampler_train = torch.utils.data.distributed.DistributedSampler(
        dataset_train,
        shuffle=True,
        seed=seed,
    )
    sampler_val = torch.utils.data.distributed.DistributedSampler(
        dataset_val,
        shuffle=False,
        seed=seed,
    )
    dataloader_train = torch.utils.data.DataLoader(
        dataset=dataset_train,
        batch_size=batch_size_per_gpu,
        num_workers=num_workers,
        pin_memory=True,
        sampler=sampler_train,
        collate_fn=collate_eomt,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=build_generator(process_seed),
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
        worker_init_fn=seed_worker,
        generator=build_generator(process_seed + 1000),
    )

    segmentor, backbone_depth, checkpoint_prefix = build_segmentor(
        arch=arch,
        h=H // 16,
        w=W // 16,
        eomt_weight=eomt_weight,
        load_eomt_decoder=load_eomt_decoder,
        num_blocks=num_blocks,
    )
    effective_num_blocks = int(getattr(segmentor, "num_blocks", num_blocks if num_blocks is not None else -1))
    if local_rank == 0:
        rank0_log(f"[config] num_blocks={effective_num_blocks}", log_file, local_rank)

    train_param_names = configure_trainable_parameters(
        segmentor,
        backbone_depth,
        protocol_cfg,
    )
    param_dicts = make_parameter_groups(segmentor, train_param_names, protocol_cfg)

    segmentor = segmentor.to(device)
    segmentor = DDP(segmentor, device_ids=[local_rank], output_device=local_rank)
    matched, skipped = load_event_encoder_weight(segmentor, event_weight, strict=True)
    if local_rank == 0:
        rank0_log(f"[load] event encoder matched={matched}, skipped={len(skipped)}", log_file, local_rank)
    if init_model_checkpoint is not None:
        init_path = Path(init_model_checkpoint).expanduser()
        init_state = torch.load(init_path, map_location="cpu")
        init_model_state = init_state["model"] if isinstance(init_state, dict) and "model" in init_state else init_state
        segmentor.module.load_state_dict(init_model_state, strict=True)
        if local_rank == 0:
            rank0_log(f"[load] init_model_checkpoint={init_path}, strict=True", log_file, local_rank)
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
        class_weights=class_weights,
        num_points=num_points,
        oversample_ratio=oversample_ratio,
        importance_sample_ratio=importance_sample_ratio,
    )
    metric_fun = MetricsSemseg_ESS(num_classes=11, ignore_label=255, class_names=DSEC_CLASS_NAMES)
    eomt_metric_fun = None
    if eval_protocol in ("eomt", "both"):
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
            events, targets = _maybe_train_hflip(events, targets, train_hflip_prob)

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
            metric_fun.reset()
            if eomt_metric_fun is not None:
                eomt_metric_fun.metrics.reset()
                eomt_metric_fun.metrics.to(device)
            for events, targets in dataloader_val:
                events = events.to(device, non_blocking=True)
                targets = move_targets_to_device(targets, device)
                seg_masks = targets_to_per_pixel(targets, ignore_index=255)

                mask_queries_logits, class_queries_logits = _forward_with_optional_hflip_tta(
                    segmentor,
                    events,
                    eval_hflip_tta,
                )
                mask_queries_logits = F.interpolate(mask_queries_logits, events.shape[-2:], mode="bilinear")
                predicts = to_per_pixel_logits_semantic(mask_queries_logits, class_queries_logits).argmax(dim=1)
                metric_fun.update_batch(predicts, seg_masks)
                if eomt_metric_fun is not None:
                    eomt_metric_fun.update_metrics_semantic(predicts, targets)

        reduce_confusion(metric_fun, device)
        if eomt_metric_fun is not None:
            reduce_eomt_confusion(eomt_metric_fun, device)
        if local_rank == 0:
            metrics_semseg = metric_fun.get_metrics_summary()
            ess_miou = float(metrics_semseg["mean_iou"])
            ess_iou_per_class = [
                float(metrics_semseg[class_name])
                for class_name in DSEC_CLASS_NAMES
            ]
            eomt_miou = None
            eomt_iou_per_class = None
            if eomt_metric_fun is not None:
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

            if eval_protocol == "eomt":
                miou = eomt_miou
                selected_iou_per_class = eomt_iou_per_class
            else:
                miou = ess_miou
                selected_iou_per_class = ess_iou_per_class
            rank0_log(
                "[Val: %d], [Iteration: %d], mIoU: %.4f, eval_protocol=%s, "
                "ESS_mIoU: %.4f, EoMT_mIoU: %s, IoU per class: %s"
                % (
                    epoch + 1,
                    iteration,
                    miou,
                    eval_protocol,
                    ess_miou,
                    "NA" if eomt_miou is None else "%.4f" % eomt_miou,
                    [round(v, 4) for v in selected_iou_per_class],
                ),
                log_file,
                local_rank,
            )

            improved = miou > best_miou
            if improved:
                best_miou = miou
                best_epoch = epoch + 1
            epochs_since_best = 0 if best_epoch <= 0 else (epoch + 1) - best_epoch
            state = {
                "epoch": epoch + 1,
                "iteration": iteration,
                "model": segmentor.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "miou": miou,
                "ess_miou": ess_miou,
                "eomt_miou": eomt_miou,
                "best_miou": best_miou,
                "best_epoch": best_epoch,
                "epochs_since_best": epochs_since_best,
                "event_weight": event_weight,
                "load_eomt_decoder": load_eomt_decoder,
                "eomt_weight": eomt_weight if load_eomt_decoder else None,
                "arch": arch,
                "num_blocks": effective_num_blocks,
                "checkpoint_prefix": checkpoint_prefix,
                "eval_protocol": eval_protocol,
                "seed": seed,
                "downstream_protocol": {
                    "name": protocol_cfg.name,
                    "tag": protocol_cfg.tag,
                    "freeze_encoder": protocol_cfg.freeze_encoder,
                    "train_samples": train_samples,
                    "train_repeat_factor": train_repeat_factor,
                },
                "loss_coefficients": {
                    "mask": mask_coefficient,
                    "dice": dice_coefficient,
                    "class": class_coefficient,
                    "no_object": no_object_coefficient,
                    "class_weights": class_weights,
                    "num_points": num_points,
                    "oversample_ratio": oversample_ratio,
                    "importance_sample_ratio": importance_sample_ratio,
                },
                "augmentation": {
                    "train_hflip_prob": train_hflip_prob,
                    "eval_hflip_tta": eval_hflip_tta,
                },
            }
            torch.save(state, checkpoint_dir / "last.pth")
            if improved:
                torch.save(state, checkpoint_dir / "best.pth")
                torch.save(segmentor.module.state_dict(), checkpoint_dir / f"{checkpoint_prefix}_best_model_only.pth")
                rank0_log("[save] best updated: %.4f" % best_miou, log_file, local_rank)
            if early_stop_patience is not None and epochs_since_best >= early_stop_patience:
                rank0_log(
                    "[early_stop] no mIoU improvement for %d epoch(s); best_miou=%.4f at epoch=%d; stopping at epoch=%d"
                    % (epochs_since_best, best_miou, best_epoch, epoch + 1),
                    log_file,
                    local_rank,
                )

        stop_training = torch.zeros(1, dtype=torch.int, device=device)
        if local_rank == 0 and early_stop_patience is not None:
            stop_training.fill_(1 if best_epoch > 0 and (epoch + 1) - best_epoch >= early_stop_patience else 0)

        if (epoch + 1) % scheduler_epoch == 0:
            scheduler.step()
        dist.barrier()
        dist.broadcast(stop_training, src=0)
        if int(stop_training.item()) == 1:
            break

    if local_rank == 0:
        rank0_log("[done] best_miou=%.4f" % best_miou, log_file, local_rank)
    dist.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--event-weight", default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument(
        "--init-model-checkpoint",
        default=None,
        help="Initialize model weights only from a downstream checkpoint/model state without restoring optimizer or epoch.",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="Override how many final ViT blocks receive EoMT query tokens. Default keeps the model class default.",
    )
    parser.add_argument("--eomt-weight", default=None)
    parser.add_argument(
        "--load-eomt-decoder",
        action="store_true",
        help="Load released EoMT downstream decoder weights. Default is off; use only pretrain event weights.",
    )
    parser.add_argument("--arch", default="vits16", choices=["vits16", "vitb16", "vitl16"])
    parser.add_argument(
        "--protocol",
        default="full",
        choices=["full", "lp"],
        help="Downstream protocol: full fine-tuning or linear probing.",
    )
    parser.add_argument("--epoch-num", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=0.9)
    parser.add_argument("--scheduler-epoch", type=int, default=5)
    parser.add_argument("--grad-clip-norm", type=float, default=0.1)
    parser.add_argument("--event-root", default=DEFAULT_EVENT_ROOT)
    parser.add_argument("--label-root", default=DEFAULT_LABEL_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=440)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-first-per-sequence", type=int, default=3)
    parser.add_argument(
        "--eval-protocol",
        default="ess",
        choices=["ess", "eomt", "both"],
        help="Validation metric used for best checkpointing. 'eomt' also logs DDD17-style EoMT metrics.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="Stop after this many validation epochs without mIoU improvement. <=0 disables early stopping.",
    )
    parser.add_argument("--mask-coefficient", type=float, default=5.0)
    parser.add_argument("--dice-coefficient", type=float, default=5.0)
    parser.add_argument("--class-coefficient", type=float, default=2.0)
    parser.add_argument("--no-object-coefficient", type=float, default=0.1)
    parser.add_argument("--class-weights", default=None)
    parser.add_argument("--num-points", type=int, default=12544)
    parser.add_argument("--oversample-ratio", type=float, default=3.0)
    parser.add_argument("--importance-sample-ratio", type=float, default=0.75)
    parser.add_argument("--train-hflip-prob", type=float, default=0.0)
    parser.add_argument("--eval-hflip-tta", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--train-repeat-factor",
        type=int,
        default=1,
        help="Repeat the full training dataset within each epoch.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    transfer(
        experiment_id=args.experiment_id,
        epoch_num=args.epoch_num,
        batch_size=args.batch_size,
        event_weight=args.event_weight,
        resume_checkpoint=args.resume_checkpoint,
        init_model_checkpoint=args.init_model_checkpoint,
        eomt_weight=args.eomt_weight,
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
        load_eomt_decoder=args.load_eomt_decoder,
        num_blocks=args.num_blocks,
        eval_protocol=args.eval_protocol,
        mask_coefficient=args.mask_coefficient,
        dice_coefficient=args.dice_coefficient,
        class_coefficient=args.class_coefficient,
        no_object_coefficient=args.no_object_coefficient,
        class_weights=_parse_class_weights(args.class_weights),
        num_points=args.num_points,
        oversample_ratio=args.oversample_ratio,
        importance_sample_ratio=args.importance_sample_ratio,
        train_hflip_prob=args.train_hflip_prob,
        eval_hflip_tta=args.eval_hflip_tta,
        train_repeat_factor=args.train_repeat_factor,
        seed=args.seed,
        protocol=args.protocol,
        early_stop_patience=args.early_stop_patience,
    )
