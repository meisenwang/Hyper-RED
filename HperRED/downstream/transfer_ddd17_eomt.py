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
import torch.nn.functional as F

from HperRED.paths import DOWNSTREAM_DATA_ROOT, VFM_BEST_ROOT, VFM_ROOT
from HperRED.dataset import DDD17_SEG_EOMT_TEST, DDD17_SEG_EOMT_TRAIN
from HperRED.dataset.ddd17_seg_eomt import (
    DEFAULT_EVENT_ROOT as DEFAULT_DDD17_EVENT_ROOT,
    DEFAULT_LABEL_ROOT as DEFAULT_DDD17_LABEL_ROOT,
)

from HperRED.models import (
    EoMT_ViTB,
    EoMT_ViTL,
    EoMT_ViTS,
    DEFAULT_EOMT_WEIGHTS,
    load_event_encoder_weight,
    to_per_pixel_logits_semantic,
)
from HperRED.downstream.criterion import MetricsSemseg_ESS, SegmentLoss_MOET, MetricsSemseg_EoMT
from HperRED.downstream.eomt_transfer_utils import (
    move_targets_to_device,
    targets_to_per_pixel,
)
from HperRED.downstream.segmentation_protocols import (
    configure_trainable_parameters,
    make_parameter_groups,
    resolve_segmentation_protocol,
)


import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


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
DEFAULT_OUTPUT_ROOT = str(VFM_ROOT / "downstream" / "seg" / "ddd17")
DDD17_CLASS_NAMES = ["flat", "background", "object", "vegetation", "human", "vehicle"]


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


class RepeatDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, repeat_factor):
        self.dataset = dataset
        self.repeat_factor = int(repeat_factor)
        if self.repeat_factor < 1:
            raise ValueError(f"repeat_factor must be >= 1, got {repeat_factor}")

    def __len__(self):
        return len(self.dataset) * self.repeat_factor

    def __getitem__(self, index):
        return self.dataset[index % len(self.dataset)]


class DistributedEvalSampler(torch.utils.data.Sampler):
    # Split the validation set across ranks without padding duplicated samples.
    def __init__(self, dataset, num_replicas=None, rank=None):
        if num_replicas is None:
            num_replicas = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if rank is None:
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"Invalid rank {rank} for num_replicas={num_replicas}")

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.indices = list(range(rank, len(dataset), num_replicas))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def rank0_log(message, log_file, local_rank):
    if local_rank != 0:
        return
    with open(log_file, "a") as f:
        f.write(message + "\n")
    print(message)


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


def transfer(
    experiment_id="SEG01-DDD17",
    epoch_num=None,
    batch_size=40,
    event_weight=None,
    eomt_weight=None,
    arch="vits16",
    encoder_lr=None,
    decoder_lr=None,
    grad_clip_norm=0.1,
    grad_accum_steps=1,
    weight_decay=None,
    scheduler_gamma=0.9,
    scheduler_epoch=5,
    load_eomt_decoder=False,
    event_root=DEFAULT_DDD17_EVENT_ROOT,
    label_root=DEFAULT_DDD17_LABEL_ROOT,
    output_root=DEFAULT_OUTPUT_ROOT,
    W=704,
    H=416,
    num_workers=4,
    val_batch_size=1,
    auto_resume=False,
    protocol="full",
    early_stop_patience=None,
    train_repeat_factor=1,
    seed=0,
    random_horizontal_flip_prob=0.0,
    event_channel_thresholds=None,
    event_channel_scales=None,
    class_weights=None,
    semantic_aux_weight=0.0,
    semantic_aux_class_weights=None,
    save_epoch_models=True,
    target_miou=None,
):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    protocol_cfg = resolve_segmentation_protocol(
        "ddd17",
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
    grad_accum_steps = int(grad_accum_steps)
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
    val_batch_size = int(val_batch_size)
    if val_batch_size < 1:
        raise ValueError(f"val_batch_size must be >= 1, got {val_batch_size}")
    if target_miou is not None:
        target_miou = float(target_miou)
    seed = int(seed)
    random_horizontal_flip_prob = float(random_horizontal_flip_prob)
    if not 0.0 <= random_horizontal_flip_prob <= 1.0:
        raise ValueError(
            "random_horizontal_flip_prob must be in [0, 1], "
            f"got {random_horizontal_flip_prob}"
        )
    if isinstance(event_channel_thresholds, str):
        event_channel_thresholds = [
            float(value.strip())
            for value in event_channel_thresholds.split(",")
            if value.strip()
        ]
    if event_channel_thresholds is not None:
        event_channel_thresholds = [float(value) for value in event_channel_thresholds]
        if len(event_channel_thresholds) != 3:
            raise ValueError(
                "event_channel_thresholds must contain exactly 3 RGB values, "
                f"got {len(event_channel_thresholds)}"
            )
        if any(value < 0.0 or value > 255.0 for value in event_channel_thresholds):
            raise ValueError(
                "event_channel_thresholds values must be in [0, 255], "
                f"got {event_channel_thresholds}"
            )
    if isinstance(event_channel_scales, str):
        event_channel_scales = [
            float(value.strip())
            for value in event_channel_scales.split(",")
            if value.strip()
        ]
    if event_channel_scales is not None:
        event_channel_scales = [float(value) for value in event_channel_scales]
        if len(event_channel_scales) != 3:
            raise ValueError(
                "event_channel_scales must contain exactly 3 RGB values, "
                f"got {len(event_channel_scales)}"
            )
        if any(value < 0.0 for value in event_channel_scales):
            raise ValueError(
                "event_channel_scales values must be non-negative, "
                f"got {event_channel_scales}"
            )
    if isinstance(class_weights, str):
        class_weights = [float(value.strip()) for value in class_weights.split(",") if value.strip()]
    if class_weights is not None:
        class_weights = [float(value) for value in class_weights]
        if len(class_weights) != 6:
            raise ValueError(f"class_weights must contain 6 values, got {len(class_weights)}")
    semantic_aux_weight = float(semantic_aux_weight)
    if semantic_aux_weight < 0.0:
        raise ValueError(f"semantic_aux_weight must be >= 0, got {semantic_aux_weight}")
    if isinstance(semantic_aux_class_weights, str):
        semantic_aux_class_weights = [
            float(value.strip())
            for value in semantic_aux_class_weights.split(",")
            if value.strip()
        ]
    if semantic_aux_class_weights is not None:
        semantic_aux_class_weights = [float(value) for value in semantic_aux_class_weights]
        if len(semantic_aux_class_weights) != 6:
            raise ValueError(
                "semantic_aux_class_weights must contain 6 values, "
                f"got {len(semantic_aux_class_weights)}"
            )

    # Set up distributed device
    dist.init_process_group(
        backend="nccl",       # Preferred backend for multi-GPU training on one machine.
        init_method="env://"  # Let torchrun provide the environment variables.
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)              # Bind this process to one GPU.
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
    if local_rank == 0:
        effective_batch_size = batch_size * grad_accum_steps
        print(
            f"[config] global batch size={batch_size}, per-GPU batch size={batch_size_per_gpu}, "
            f"grad_accum_steps={grad_accum_steps}, effective batch size={effective_batch_size}"
        )
        print(f"[config] load_eomt_decoder={load_eomt_decoder}")
        if load_eomt_decoder:
            print(f"[config] eomt_weight={eomt_weight or DEFAULT_EOMT_WEIGHTS[arch]}")
        print(f"[init] == local rank: {local_rank} ==")

    # Set project pathway
    project_dir = Path(output_root) / experiment_id
    checkpoint_dir = project_dir / "checkpoints"
    if local_rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    log_file = str(project_dir / "train.log")
    if local_rank == 0:
        rank0_log(f"[config] experiment_id={experiment_id}", log_file, local_rank)
        rank0_log(f"[config] arch={arch}", log_file, local_rank)
        rank0_log(
            f"[config] downstream_protocol={protocol_cfg.tag}, "
            f"freeze_encoder={protocol_cfg.freeze_encoder}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] event_root={event_root}", log_file, local_rank)
        rank0_log(f"[config] label_root={label_root}", log_file, local_rank)
        rank0_log(f"[config] size={W}x{H}, patch_grid={W // 16}x{H // 16}", log_file, local_rank)
        rank0_log(
            f"[config] epochs={epoch_num}, encoder_lr={encoder_lr}, decoder_lr={decoder_lr}, "
            f"weight_decay={weight_decay}, scheduler=exponential, gamma={scheduler_gamma}, "
            f"scheduler_epoch={scheduler_epoch}, grad_clip_norm={grad_clip_norm}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] train_repeat_factor={train_repeat_factor}", log_file, local_rank)
        rank0_log(
            f"[config] base_seed={seed}, process_seed=base_seed+global_rank, "
            f"random_horizontal_flip_prob={random_horizontal_flip_prob}, "
            f"class_weights={class_weights}",
            log_file,
            local_rank,
        )
        rank0_log(
            f"[config] event_channel_thresholds={event_channel_thresholds}, "
            f"event_channel_scales={event_channel_scales}",
            log_file,
            local_rank,
        )
        rank0_log(
            f"[config] val_batch_size={val_batch_size}, "
            f"target_miou={target_miou if target_miou is not None else 'disabled'}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] auto_resume={auto_resume}", log_file, local_rank)
        rank0_log(
            f"[config] semantic_aux_weight={semantic_aux_weight}, "
            f"semantic_aux_class_weights={semantic_aux_class_weights}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] save_epoch_models={save_epoch_models}", log_file, local_rank)
        rank0_log(
            f"[config] early_stop_patience={early_stop_patience if early_stop_patience is not None else 'disabled'}",
            log_file,
            local_rank,
        )

    # Build dataloaders
    if DDD17_SEG_EOMT_TRAIN is None or DDD17_SEG_EOMT_TEST is None:
        raise ImportError(
            "Repository-native DDD17 dataset classes are unavailable. "
            "Check the HperRED.dataset installation."
        )
    dataset_train = DDD17_SEG_EOMT_TRAIN(
        split="train",
        event_root=event_root,
        label_root=label_root,
        W=W,
        H=H,
        random_horizontal_flip_prob=random_horizontal_flip_prob,
        event_channel_thresholds=event_channel_thresholds,
        event_channel_scales=event_channel_scales,
    )
    train_samples = len(dataset_train)
    dataset_val = DDD17_SEG_EOMT_TEST(
        split="test",
        event_root=event_root,
        label_root=label_root,
        W=W,
        H=H,
        event_channel_thresholds=event_channel_thresholds,
        event_channel_scales=event_channel_scales,
    )
    if local_rank == 0:
        rank0_log(
            f"[config] train_samples={train_samples}",
            log_file,
            local_rank,
        )
    if train_repeat_factor > 1:
        dataset_train = RepeatDataset(dataset_train, train_repeat_factor)
    sampler_train = torch.utils.data.distributed.DistributedSampler(dataset_train, shuffle=True, seed=seed)
    sampler_val = DistributedEvalSampler(dataset_val)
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
        batch_size=val_batch_size,
        num_workers=val_num_workers,
        pin_memory=True,
        sampler=sampler_val,
        collate_fn=collate_eomt,
        persistent_workers=val_num_workers > 0,
        worker_init_fn=seed_worker,
        generator=build_generator(process_seed + 1000),
    )

    # Create the EoMT segmentor and replace its encoder with our pretrained event encoder.
    if arch == "vits16":
        segmentor = EoMT_ViTS(
            h=H // 16,
            w=W // 16,
            num_classes=6,
            eomt_weight=eomt_weight,
            load_eomt_decoder=load_eomt_decoder,
        )
        backbone_depth = 12
        checkpoint_prefix = "EoMT_ViTS"
    elif arch == "vitb16":
        segmentor = EoMT_ViTB(
            h=H // 16,
            w=W // 16,
            num_classes=6,
            eomt_weight=eomt_weight,
            load_eomt_decoder=load_eomt_decoder,
        )
        backbone_depth = 12
        checkpoint_prefix = "EoMT_ViTB"
    elif arch == "vitl16":
        segmentor = EoMT_ViTL(
            h=H // 16,
            w=W // 16,
            num_classes=6,
            eomt_weight=eomt_weight,
            load_eomt_decoder=load_eomt_decoder,
        )
        backbone_depth = 24
        checkpoint_prefix = "EoMT_ViTL"
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    if event_weight is None:
        if arch not in DEFAULT_EVENT_WEIGHTS:
            raise ValueError(f"No default event encoder checkpoint for arch={arch}. Pass event_weight explicitly.")
        event_weight = DEFAULT_EVENT_WEIGHTS[arch]

    train_param_names = configure_trainable_parameters(
        segmentor,
        backbone_depth,
        protocol_cfg,
    )
    param_dicts = make_parameter_groups(segmentor, train_param_names, protocol_cfg)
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


    # Set multi-GPU train
    segmentor = segmentor.to(device)
    segmentor = DDP(segmentor,device_ids=[local_rank],output_device=local_rank)

    matched, skipped = load_event_encoder_weight(segmentor, event_weight, strict=True)
    if local_rank == 0:
        rank0_log(f"[load] event encoder: {event_weight}, matched={matched}, skipped={len(skipped)}", log_file, local_rank)


    # Set optimizer
    optimizer = torch.optim.AdamW(param_dicts, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=scheduler_gamma)

    # Set loss functions
    loss_fun = SegmentLoss_MOET(num_classes=6, ignore_index=255, class_weights=class_weights)
    semantic_aux_weight_tensor = None
    if semantic_aux_class_weights is not None:
        semantic_aux_weight_tensor = torch.tensor(
            semantic_aux_class_weights,
            dtype=torch.float32,
            device=device,
        )
    ess_metric_fun = MetricsSemseg_ESS(num_classes=6, ignore_label=255, class_names=DDD17_CLASS_NAMES)
    eomt_metric_fun = MetricsSemseg_EoMT(num_classes=6, ignore_label=255)

    start_epoch = 0
    iteration = 1
    best_miou = float("-inf")
    best_epoch = 0
    if auto_resume:
        last_checkpoint = checkpoint_dir / "last.pth"
        if last_checkpoint.is_file():
            checkpoint = torch.load(last_checkpoint, map_location="cpu")
            segmentor.module.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = int(checkpoint["epoch"])
            iteration = int(checkpoint["iteration"])
            best_miou = float(checkpoint["best_miou"])
            best_epoch = int(checkpoint["best_epoch"])
            if local_rank == 0:
                rank0_log(
                    "[resume] loaded %s; start_epoch=%d, iteration=%d, best_miou=%.4f, best_epoch=%d"
                    % (last_checkpoint, start_epoch, iteration, best_miou, best_epoch),
                    log_file,
                    local_rank,
                )
            if start_epoch > 0 and start_epoch % scheduler_epoch == 0:
                scheduler.step()
                if local_rank == 0:
                    rank0_log(
                        "[resume] advanced scheduler once after epoch %d boundary; lr=%s"
                        % (start_epoch, [group["lr"] for group in optimizer.param_groups]),
                        log_file,
                        local_rank,
                    )
        elif local_rank == 0:
            rank0_log("[resume] no existing checkpoint found; starting from epoch 1", log_file, local_rank)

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
        optimizer.zero_grad()
        for i, (events, targets) in enumerate(dataloader_train):
            # [B,3,H,W]
            events = events.to(device)
            targets = move_targets_to_device(targets, device)

            # ==For EoMT==
            # [B, Q-Num, h_mask, w_mask], [B, Q-Num, Class+1]
            mask_queries_logits, class_queries_logits = segmentor(events)  # EoMT

            loss, loss_masks, loss_dice, loss_cross_entropy = loss_fun(
                mask_queries_logits,
                class_queries_logits,
                targets=targets,
            )

            semantic_aux_loss = loss.new_zeros(())
            if semantic_aux_weight > 0.0:
                semantic_scores = to_per_pixel_logits_semantic(
                    mask_queries_logits,
                    class_queries_logits,
                )
                semantic_targets = targets_to_per_pixel(targets, ignore_index=255)
                if semantic_targets.shape[-2:] != semantic_scores.shape[-2:]:
                    semantic_targets = F.interpolate(
                        semantic_targets[:, None].float(),
                        size=semantic_scores.shape[-2:],
                        mode="nearest",
                    )[:, 0].long()
                semantic_aux_loss = F.cross_entropy(
                    torch.log(semantic_scores.clamp_min(1e-6)),
                    semantic_targets,
                    weight=semantic_aux_weight_tensor,
                    ignore_index=255,
                )
                loss = loss + semantic_aux_weight * semantic_aux_loss

            (loss / grad_accum_steps).backward()
            should_step = ((i + 1) % grad_accum_steps == 0) or ((i + 1) == len(dataloader_train))
            if should_step:
                torch.nn.utils.clip_grad_norm_(segmentor.parameters(), grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad()

            if iteration % 10 == 1:
                log_str = "[Train: %d], [Iteration: %d], Segment Loss: %.4f, Mask Loss: %.4f, Dice Loss: %.4f, CE Loss: %.4f, Semantic Aux Loss: %.4f" % (
                epoch + 1, iteration, loss.item(), loss_masks.item(), loss_dice.item(), loss_cross_entropy.item(), semantic_aux_loss.item())
                rank0_log(log_str, log_file, local_rank)

            iteration += 1
            torch.cuda.empty_cache()

        torch.cuda.empty_cache()

        # Validation and Visual
        with torch.no_grad():
            segmentor.eval()
            ess_metric_fun.reset()
            eomt_metric_fun.metrics.reset()
            eomt_metric_fun.metrics.to(device)
            local_val_samples = 0
            local_valid_val_pixels = torch.zeros((), dtype=torch.long, device=device)
            for i, (events, targets) in enumerate(dataloader_val):
                # [B,3,H,W]
                events = events.to(device)
                targets = move_targets_to_device(targets, device)
                local_val_samples += int(events.shape[0])
                seg_masks = targets_to_per_pixel(targets, ignore_index=255)
                local_valid_val_pixels += (seg_masks != 255).sum()

                # [B, Q-Num, h_mask, w_mask], [B, Q-Num, Class+1]
                mask_queries_logits, class_queries_logits = segmentor(events)
                mask_queries_logits = F.interpolate(mask_queries_logits, events.shape[-2:], mode="bilinear")
                # [B,Class,H,W]
                predicts = to_per_pixel_logits_semantic(mask_queries_logits, class_queries_logits)

                # [B,H,W]
                predicts = predicts.argmax(dim=1)
                ess_metric_fun.update_batch(predicts, seg_masks)

                eomt_metric_fun.metrics.to(device)
                eomt_metric_fun.update_metrics_semantic(predicts, targets)
                torch.cuda.empty_cache()

        torch.cuda.empty_cache()

        val_stats_tensor = torch.stack(
            (
                torch.tensor(local_val_samples, dtype=torch.long, device=device),
                local_valid_val_pixels,
            )
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(val_stats_tensor, op=dist.ReduceOp.SUM)
        evaluated_val_samples = int(val_stats_tensor[0].item())
        evaluated_valid_pixels = int(val_stats_tensor[1].item())
        reduce_confusion(ess_metric_fun, device)
        reduce_eomt_confusion(eomt_metric_fun, device)
        ess_confusion_pixels = int(ess_metric_fun.metrics_acc.sum().item())
        eomt_confusion_pixels = int(eomt_metric_fun.metrics.confmat.sum().item())
        expected_val_samples = len(dataset_val)
        validation_complete = (
            evaluated_val_samples == expected_val_samples
            and ess_confusion_pixels == evaluated_valid_pixels
            and eomt_confusion_pixels == evaluated_valid_pixels
        )
        if local_rank == 0:
            rank0_log(
                f"[Val: {epoch + 1}], evaluated_samples={evaluated_val_samples}, "
                f"expected_samples={expected_val_samples}, "
                f"valid_pixels={evaluated_valid_pixels}, "
                f"ess_confusion_pixels={ess_confusion_pixels}, "
                f"eomt_confusion_pixels={eomt_confusion_pixels}, "
                f"validation_complete={validation_complete}",
                log_file,
                local_rank,
            )
        if not validation_complete:
            raise RuntimeError(
                "Incomplete or inconsistent DDD17 validation: "
                f"samples={evaluated_val_samples}/{expected_val_samples}, "
                f"valid_pixels={evaluated_valid_pixels}, "
                f"ess_confusion_pixels={ess_confusion_pixels}, "
                f"eomt_confusion_pixels={eomt_confusion_pixels}"
            )
        if local_rank == 0:
            metrics_semseg = ess_metric_fun.get_metrics_summary()
            ess_miou = float(metrics_semseg["mean_iou"])
            ess_log_str = "[Val: %d], [Iteration: %d], ESS-Metrics:" % (epoch + 1, iteration) + str(metrics_semseg)
            rank0_log(ess_log_str, log_file, local_rank)

            iou_per_class = eomt_metric_fun.metrics.compute()
            eomt_miou = float(iou_per_class.mean() * 100)
            eomt_iou_per_class = [float(i * 100) for i in iou_per_class]
            eomt_log_str = "[Val: %d], [Iteration: %d], EoMT-Metrics:" % (epoch + 1, iteration) + "  miou:" + str(
                eomt_miou) + "  iou_per_class:" + str(eomt_iou_per_class)
            rank0_log(eomt_log_str, log_file, local_rank)

        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        stop_training = torch.zeros(1, dtype=torch.int, device=device)
        # Save Checkpoints
        # if epoch % 2 == 0:
        if local_rank == 0:
            improved = ess_miou > best_miou
            if improved:
                best_miou = ess_miou
                best_epoch = epoch + 1
            epochs_since_best = 0 if best_epoch <= 0 else (epoch + 1) - best_epoch
            model_state = segmentor.module.state_dict()
            if save_epoch_models:
                torch.save(
                    segmentor.state_dict(),
                    checkpoint_dir / f'{checkpoint_prefix}_Segmentor_EP{epoch + 1:02d}.pth',
                )
            state = {
                "epoch": epoch + 1,
                "iteration": iteration,
                "model": model_state,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "miou": ess_miou,
                "ess_miou": ess_miou,
                "eomt_miou": eomt_miou,
                "best_miou": best_miou,
                "best_epoch": best_epoch,
                "epochs_since_best": epochs_since_best,
                "event_weight": event_weight,
                "load_eomt_decoder": load_eomt_decoder,
                "eomt_weight": eomt_weight if load_eomt_decoder else None,
                "train_repeat_factor": train_repeat_factor,
                "seed": seed,
                "random_horizontal_flip_prob": random_horizontal_flip_prob,
                "event_channel_thresholds": event_channel_thresholds,
                "event_channel_scales": event_channel_scales,
                "class_weights": class_weights,
                "semantic_aux_weight": semantic_aux_weight,
                "semantic_aux_class_weights": semantic_aux_class_weights,
                "evaluated_val_samples": evaluated_val_samples,
                "expected_val_samples": expected_val_samples,
                "evaluated_valid_pixels": evaluated_valid_pixels,
                "ess_confusion_pixels": ess_confusion_pixels,
                "eomt_confusion_pixels": eomt_confusion_pixels,
                "validation_complete": validation_complete,
                "target_miou": target_miou,
                "auto_resume": auto_resume,
                "arch": arch,
                "checkpoint_prefix": checkpoint_prefix,
                "downstream_protocol": {
                    "name": protocol_cfg.name,
                    "tag": protocol_cfg.tag,
                    "freeze_encoder": protocol_cfg.freeze_encoder,
                    "train_samples": train_samples,
                },
            }
            torch.save(state, checkpoint_dir / "last.pth")
            if improved:
                torch.save(state, checkpoint_dir / "best.pth")
                torch.save(model_state, checkpoint_dir / f"{checkpoint_prefix}_best_model_only.pth")
                rank0_log("[save] best updated: %.4f" % best_miou, log_file, local_rank)
            if early_stop_patience is not None and epochs_since_best >= early_stop_patience:
                rank0_log(
                    "[early_stop] no mIoU improvement for %d epoch(s); best_miou=%.4f at epoch=%d; stopping at epoch=%d"
                    % (epochs_since_best, best_miou, best_epoch, epoch + 1),
                    log_file,
                    local_rank,
                )
                stop_training.fill_(1)
            if target_miou is not None and eomt_miou > target_miou:
                rank0_log(
                    "[target] strict mIoU target reached: %.6f > %.6f; checkpoint saved; stopping"
                    % (eomt_miou, target_miou),
                    log_file,
                    local_rank,
                )
                stop_training.fill_(1)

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
    parser.add_argument("--experiment-id", default="SEG-DDD17")
    parser.add_argument("--event-weight", default=None)
    parser.add_argument("--eomt-weight", default=None)
    parser.add_argument("--arch", choices=["vits16", "vitb16", "vitl16"], default="vits16")
    parser.add_argument(
        "--protocol",
        default="full",
        choices=["full", "lp"],
        help="Downstream protocol: full fine-tuning or linear probing.",
    )
    parser.add_argument("--epoch-num", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=0.9)
    parser.add_argument("--scheduler-epoch", type=int, default=5)
    parser.add_argument("--grad-clip-norm", type=float, default=0.1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--load-eomt-decoder", action="store_true")
    parser.add_argument("--event-root", default=DEFAULT_DDD17_EVENT_ROOT)
    parser.add_argument("--label-root", default=DEFAULT_DDD17_LABEL_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--width", type=int, default=704)
    parser.add_argument("--height", type=int, default=416)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--val-batch-size",
        type=int,
        default=1,
        help="Per-rank validation batch size. Validation still covers every sample exactly once.",
    )
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="Stop after this many validation epochs without mIoU improvement. <=0 disables early stopping.",
    )
    parser.add_argument(
        "--train-repeat-factor",
        type=int,
        default=1,
        help="Repeat the full training dataset within each epoch.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--random-horizontal-flip-prob", type=float, default=0.0)
    parser.add_argument(
        "--event-channel-thresholds",
        default=None,
        help=(
            "Optional three comma-separated RGB thresholds applied to event images before resizing; "
            "values below each threshold are set to zero."
        ),
    )
    parser.add_argument(
        "--event-channel-scales",
        default=None,
        help=(
            "Optional three comma-separated non-negative RGB scales applied after thresholding "
            "and before resizing."
        ),
    )
    parser.add_argument(
        "--class-weights",
        default=None,
        help="Optional comma-separated weights for flat,background,object,vegetation,human,vehicle.",
    )
    parser.add_argument(
        "--semantic-aux-weight",
        type=float,
        default=0.0,
        help="Optional auxiliary per-pixel semantic CE weight at the native mask-logit resolution.",
    )
    parser.add_argument(
        "--semantic-aux-class-weights",
        default=None,
        help="Optional six comma-separated class weights for the auxiliary semantic CE.",
    )
    parser.add_argument(
        "--no-epoch-models",
        action="store_true",
        help="Skip redundant per-epoch model-only files; keep last.pth and best.pth.",
    )
    parser.add_argument(
        "--target-miou",
        type=float,
        default=None,
        help="After saving the completed validation checkpoint, stop when mIoU is strictly greater than this value.",
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    transfer(
        experiment_id=args.experiment_id,
        epoch_num=args.epoch_num,
        batch_size=args.batch_size,
        event_weight=args.event_weight,
        eomt_weight=args.eomt_weight,
        arch=args.arch,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
        grad_clip_norm=args.grad_clip_norm,
        grad_accum_steps=args.grad_accum_steps,
        weight_decay=args.weight_decay,
        scheduler_gamma=args.scheduler_gamma,
        scheduler_epoch=args.scheduler_epoch,
        load_eomt_decoder=args.load_eomt_decoder,
        event_root=args.event_root,
        label_root=args.label_root,
        output_root=args.output_root,
        W=args.width,
        H=args.height,
        num_workers=args.num_workers,
        val_batch_size=args.val_batch_size,
        auto_resume=args.auto_resume,
        protocol=args.protocol,
        early_stop_patience=args.early_stop_patience,
        train_repeat_factor=args.train_repeat_factor,
        seed=args.seed,
        random_horizontal_flip_prob=args.random_horizontal_flip_prob,
        event_channel_thresholds=args.event_channel_thresholds,
        event_channel_scales=args.event_channel_scales,
        class_weights=args.class_weights,
        semantic_aux_weight=args.semantic_aux_weight,
        semantic_aux_class_weights=args.semantic_aux_class_weights,
        save_epoch_models=not args.no_epoch_models,
        target_miou=args.target_miou,
    )
