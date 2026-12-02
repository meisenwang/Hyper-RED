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
from torchmetrics.classification import MulticlassConfusionMatrix

from HperRED.paths import DEFAULT_EVENT_WEIGHTS, VFM_ROOT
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
from HperRED.distributed import launch_workers
from HperRED.downstream.criterion import MetricsSemseg_EoMT, SegmentLoss_MOET, summarize_ess_confusion
from HperRED.downstream.eomt_transfer_utils import (
    move_targets_to_device,
    targets_to_per_pixel,
)
from HperRED.downstream.segmentation_protocols import (
    configure_trainable_parameters,
    make_parameter_groups,
    segmentation_defaults,
    fill_segmentation_args,
)


import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


DEFAULT_OUTPUT_ROOT = str(VFM_ROOT / "downstream" / "seg" / "ddd17")
DDD17_CLASS_NAMES = ["flat", "background", "object", "vegetation", "human", "vehicle"]


def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_eomt(batch):
    events, targets = zip(*batch)
    return torch.stack(events, dim=0), list(targets)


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


def reduce_eomt_confusion(eomt_metric_fun, device):
    confusion = eomt_metric_fun.metrics.confmat.to(device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(confusion, op=dist.ReduceOp.SUM)
    eomt_metric_fun.metrics.confmat = confusion


def make_optimizer_and_scheduler(model, train_names, encoder_lr, decoder_lr, weight_decay, gamma):
    groups = make_parameter_groups(model, train_names, encoder_lr, decoder_lr)
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    return optimizer, torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)


def transfer(
    experiment_id=None,
    epoch_num=None,
    batch_size=None,
    event_weight=None,
    eomt_weight=None,
    arch="vits16",
    encoder_lr=None,
    decoder_lr=None,
    grad_clip_norm=0.1,
    grad_accum_steps=None,
    weight_decay=None,
    scheduler_gamma=0.9,
    scheduler_epoch=5,
    event_root=DEFAULT_DDD17_EVENT_ROOT,
    label_root=DEFAULT_DDD17_LABEL_ROOT,
    output_root=DEFAULT_OUTPUT_ROOT,
    W=704,
    H=416,
    num_workers=4,
    val_batch_size=None,
    auto_resume=None,
    early_stop_patience=None,
    seed=None,
    save_epoch_models=None,
    shuffle_each_epoch=None,
    optimizer_restart_epochs=None,
    loader_restart_epoch=None,
    val_batch_size_after_restart=None,
):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    defaults = segmentation_defaults("ddd17", arch)
    if experiment_id is None:
        experiment_id = defaults["experiment_id"]
    if batch_size is None:
        batch_size = defaults["batch_size"]
    if grad_accum_steps is None:
        grad_accum_steps = defaults["grad_accum_steps"]
    if shuffle_each_epoch is None:
        shuffle_each_epoch = defaults["shuffle_each_epoch"]
    if optimizer_restart_epochs is None:
        optimizer_restart_epochs = defaults["optimizer_restart_epochs"]
    if loader_restart_epoch is None:
        loader_restart_epoch = defaults["loader_restart_epoch"]
    if val_batch_size_after_restart is None:
        val_batch_size_after_restart = val_batch_size or defaults["val_batch_size_after_restart"]
    if val_batch_size is None:
        val_batch_size = defaults["val_batch_size"]
    if auto_resume is None:
        auto_resume = defaults["auto_resume"]
    if save_epoch_models is None:
        save_epoch_models = defaults["save_epoch_models"]
    if early_stop_patience is None:
        early_stop_patience = defaults["early_stop_patience"]
    if seed is None:
        seed = defaults["seed"]
    epoch_num = defaults["epoch_num"] if epoch_num is None else epoch_num
    encoder_lr = defaults["encoder_lr"] if encoder_lr is None else encoder_lr
    decoder_lr = defaults["decoder_lr"] if decoder_lr is None else decoder_lr
    weight_decay = defaults["weight_decay"] if weight_decay is None else weight_decay
    if early_stop_patience is not None and early_stop_patience <= 0:
        early_stop_patience = None
    grad_accum_steps = int(grad_accum_steps)
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
    val_batch_size = int(val_batch_size)
    if val_batch_size < 1:
        raise ValueError(f"val_batch_size must be >= 1, got {val_batch_size}")
    if val_batch_size_after_restart is None:
        val_batch_size_after_restart = val_batch_size
    if val_batch_size_after_restart < 1 or loader_restart_epoch < 0 or any(e < 1 for e in optimizer_restart_epochs):
        raise ValueError("Stage batch sizes and optimizer restart epochs must be positive, and loader restart epoch >= 0")
    dist.init_process_group(
        backend="nccl",
        init_method="env://"
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
    # The full DDD17 run used the same seed on every rank.
    process_seed = None if seed is None else int(seed)
    if process_seed is not None:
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
        print(f"[init] == local rank: {local_rank} ==")

    project_dir = Path(output_root) / experiment_id
    checkpoint_dir = project_dir / "checkpoints"
    if local_rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    log_file = str(project_dir / "train.log")
    if local_rank == 0:
        rank0_log(f"[config] experiment_id={experiment_id}", log_file, local_rank)
        rank0_log(f"[config] arch={arch}", log_file, local_rank)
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
        rank0_log(
            f"[config] val_batch_size={val_batch_size}, loader_restart_epoch={loader_restart_epoch}, "
            f"val_batch_size_after_restart={val_batch_size_after_restart}, "
            f"shuffle_each_epoch={shuffle_each_epoch}, optimizer_restart_epochs={optimizer_restart_epochs}",
            log_file,
            local_rank,
        )
        rank0_log(f"[config] auto_resume={auto_resume}", log_file, local_rank)
        rank0_log(f"[config] save_epoch_models={save_epoch_models}", log_file, local_rank)
        rank0_log(
            f"[config] early_stop_patience={early_stop_patience if early_stop_patience is not None else 'disabled'}",
            log_file,
            local_rank,
        )

    dataset_train = DDD17_SEG_EOMT_TRAIN(
        split="train",
        event_root=event_root,
        label_root=label_root,
        W=W,
        H=H,
    )
    train_samples = len(dataset_train)
    dataset_val = DDD17_SEG_EOMT_TEST(
        split="test",
        event_root=event_root,
        label_root=label_root,
        W=W,
        H=H,
    )
    if local_rank == 0:
        rank0_log(
            f"[config] train_samples={train_samples}",
            log_file,
            local_rank,
        )
    sampler_train = torch.utils.data.distributed.DistributedSampler(dataset_train, shuffle=True, seed=0 if seed is None else seed)
    sampler_val = DistributedEvalSampler(dataset_val)

    def make_loaders(current_val_batch_size):
        dataloader_train = torch.utils.data.DataLoader(
            dataset=dataset_train,
            batch_size=batch_size_per_gpu,
            num_workers=num_workers,
            pin_memory=True,
            sampler=sampler_train,
            collate_fn=collate_eomt,
            persistent_workers=num_workers > 0,
        )
        val_num_workers = max(1, num_workers // 2)
        dataloader_val = torch.utils.data.DataLoader(
            dataset=dataset_val,
            batch_size=current_val_batch_size,
            num_workers=val_num_workers,
            pin_memory=True,
            sampler=sampler_val,
            collate_fn=collate_eomt,
            persistent_workers=val_num_workers > 0,
        )
        return dataloader_train, dataloader_val

    if arch == "vits16":
        segmentor = EoMT_ViTS(
            h=H // 16,
            w=W // 16,
            num_classes=6,
            eomt_weight=eomt_weight,
            load_eomt_decoder=True,
        )
        backbone_depth = 12
        checkpoint_prefix = "EoMT_ViTS"
    elif arch == "vitb16":
        segmentor = EoMT_ViTB(
            h=H // 16,
            w=W // 16,
            num_classes=6,
            eomt_weight=eomt_weight,
            load_eomt_decoder=True,
        )
        backbone_depth = 12
        checkpoint_prefix = "EoMT_ViTB"
    elif arch == "vitl16":
        segmentor = EoMT_ViTL(
            h=H // 16,
            w=W // 16,
            num_classes=6,
            eomt_weight=eomt_weight,
            load_eomt_decoder=True,
        )
        backbone_depth = 24
        checkpoint_prefix = "EoMT_ViTL"
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    if event_weight is None:
        if arch not in DEFAULT_EVENT_WEIGHTS:
            raise ValueError(f"No default event encoder checkpoint for arch={arch}. Pass event_weight explicitly.")
        event_weight = str(DEFAULT_EVENT_WEIGHTS[arch])

    train_param_names = configure_trainable_parameters(segmentor, backbone_depth)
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


    segmentor = segmentor.to(device)
    segmentor = DDP(segmentor,device_ids=[local_rank],output_device=local_rank)

    matched, skipped = load_event_encoder_weight(segmentor, event_weight, strict=True)
    if local_rank == 0:
        rank0_log(f"[load] event encoder: {event_weight}, matched={matched}, skipped={len(skipped)}", log_file, local_rank)


    optimizer, scheduler = make_optimizer_and_scheduler(
        segmentor.module, train_param_names, encoder_lr, decoder_lr, weight_decay, scheduler_gamma
    )

    loss_fun = SegmentLoss_MOET(num_classes=6, ignore_index=255)
    ess_metric = MulticlassConfusionMatrix(num_classes=6, ignore_index=255, validate_args=False).to(device)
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

    # The ViT-L run restarted from the full epoch-7 checkpoint in a newly seeded process.
    initial_rng_state = None
    if loader_restart_epoch > start_epoch + 1:
        initial_rng_state = (
            random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(device)
        )
    for epoch in range(start_epoch, epoch_num):
        epoch_number = epoch + 1
        if epoch_number in optimizer_restart_epochs:
            optimizer, scheduler = make_optimizer_and_scheduler(
                segmentor.module, train_param_names, encoder_lr, decoder_lr, weight_decay, scheduler_gamma
            )
            rank0_log(f"[stage] epoch {epoch_number}: reset AdamW and LR scheduler", log_file, local_rank)
        if epoch_number == loader_restart_epoch and initial_rng_state is not None:
            python_state, numpy_state, cpu_state, cuda_state = initial_rng_state
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(cuda_state, device)
        if epoch == start_epoch or epoch_number == loader_restart_epoch:
            current_val_batch_size = val_batch_size
            if loader_restart_epoch and epoch_number >= loader_restart_epoch:
                current_val_batch_size = val_batch_size_after_restart
            dataloader_train, dataloader_val = make_loaders(current_val_batch_size)
        if shuffle_each_epoch:
            sampler_train.set_epoch(epoch)
        segmentor.train()
        optimizer.zero_grad()
        for i, (events, targets) in enumerate(dataloader_train):
            # [B,3,H,W]
            events = events.to(device)
            targets = move_targets_to_device(targets, device)

            # [B, Q-Num, h_mask, w_mask], [B, Q-Num, Class+1]
            mask_queries_logits, class_queries_logits = segmentor(events)

            loss, loss_masks, loss_dice, loss_cross_entropy = loss_fun(
                mask_queries_logits,
                class_queries_logits,
                targets=targets,
            )

            (loss / grad_accum_steps).backward()
            should_step = ((i + 1) % grad_accum_steps == 0) or ((i + 1) == len(dataloader_train))
            if should_step:
                torch.nn.utils.clip_grad_norm_(segmentor.parameters(), grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad()

            if iteration % 10 == 1:
                log_str = "[Train: %d], [Iteration: %d], Segment Loss: %.4f, Mask Loss: %.4f, Dice Loss: %.4f, CE Loss: %.4f" % (
                epoch + 1, iteration, loss.item(), loss_masks.item(), loss_dice.item(), loss_cross_entropy.item())
                rank0_log(log_str, log_file, local_rank)

            iteration += 1
            torch.cuda.empty_cache()

        torch.cuda.empty_cache()

        with torch.no_grad():
            segmentor.eval()
            ess_metric.reset()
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
                ess_metric.update(predicts.reshape(-1), seg_masks.reshape(-1))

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
        ess_confusion = ess_metric.compute()
        reduce_eomt_confusion(eomt_metric_fun, device)
        ess_confusion_pixels = int(ess_confusion.sum().item())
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
            metrics_semseg = summarize_ess_confusion(ess_confusion, DDD17_CLASS_NAMES)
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
                "load_eomt_decoder": True,
                "eomt_weight": eomt_weight,
                "seed": seed,
                "evaluated_val_samples": evaluated_val_samples,
                "expected_val_samples": expected_val_samples,
                "evaluated_valid_pixels": evaluated_valid_pixels,
                "ess_confusion_pixels": ess_confusion_pixels,
                "eomt_confusion_pixels": eomt_confusion_pixels,
                "validation_complete": validation_complete,
                "auto_resume": auto_resume,
                "arch": arch,
                "checkpoint_prefix": checkpoint_prefix,
                "downstream_protocol": {
                    "name": "full",
                    "tag": "full",
                    "freeze_encoder": False,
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
        if (epoch + 1) % scheduler_epoch == 0:
            scheduler.step()
        dist.barrier()
        dist.broadcast(stop_training, src=0)
        if int(stop_training.item()) == 1:
            break

    if local_rank == 0:
        rank0_log("[done] best_miou=%.4f" % best_miou, log_file, local_rank)
    dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--event-weight", default=None)
    parser.add_argument("--eomt-weight", default=None)
    parser.add_argument("--arch", choices=["vits16", "vitb16", "vitl16"], default="vits16")
    parser.add_argument("--protocol", choices=["full"], default="full", help="Full fine-tuning.")
    parser.add_argument("--epoch-num", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--encoder-lr", type=float, default=None)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--scheduler-gamma", type=float, default=0.9)
    parser.add_argument("--scheduler-epoch", type=int, default=5)
    parser.add_argument("--grad-clip-norm", type=float, default=0.1)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--event-root", default=DEFAULT_DDD17_EVENT_ROOT)
    parser.add_argument("--label-root", default=DEFAULT_DDD17_LABEL_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--width", type=int, default=704)
    parser.add_argument("--height", type=int, default=416)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--val-batch-size",
        type=int,
        default=None,
        help="Per-rank validation batch size. Validation still covers every sample exactly once.",
    )
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="Stop after this many validation epochs without mIoU improvement. <=0 disables early stopping.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--epoch-models",
        dest="save_epoch_models",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Control saving of per-epoch model-only files in addition to last.pth and best.pth.",
    )
    parser.add_argument("--shuffle-each-epoch", action=argparse.BooleanOptionalAction, default=None,
                        help="Advance the distributed training sampler to a new permutation each epoch.")
    parser.add_argument("--optimizer-restart-epochs", type=int, nargs="*", default=None,
                        help="One-based epochs that start with fresh AdamW moments and initial learning rates. "
                             "Pass the flag without values to disable optimizer restarts.")
    parser.add_argument("--loader-restart-epoch", type=int, default=None,
                        help="One-based epoch at which the original run restarted its loaders and RNGs. 0 disables.")
    parser.add_argument("--val-batch-size-after-restart", type=int, default=None,
                        help="Per-rank validation batch size from the loader restart epoch onward.")
    args = parser.parse_args(argv)
    if args.val_batch_size is not None and args.val_batch_size_after_restart is None:
        args.val_batch_size_after_restart = args.val_batch_size
    args = fill_segmentation_args(args, "ddd17")
    if args.event_weight is None:
        args.event_weight = str(DEFAULT_EVENT_WEIGHTS[args.arch])
    if args.eomt_weight is None:
        args.eomt_weight = str(DEFAULT_EOMT_WEIGHTS[args.arch])
    return args


if __name__ == '__main__':
    args = parse_args()
    launch_workers(__file__, args.world_size)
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
        event_root=args.event_root,
        label_root=args.label_root,
        output_root=args.output_root,
        W=args.width,
        H=args.height,
        num_workers=args.num_workers,
        val_batch_size=args.val_batch_size,
        auto_resume=args.auto_resume,
        early_stop_patience=args.early_stop_patience,
        seed=args.seed,
        save_epoch_models=args.save_epoch_models,
        shuffle_each_epoch=args.shuffle_each_epoch,
        optimizer_restart_epochs=args.optimizer_restart_epochs,
        loader_restart_epoch=args.loader_restart_epoch,
        val_batch_size_after_restart=args.val_batch_size_after_restart,
    )
