import argparse
import json
import logging
import os
import random
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for path in (THIS_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dataset.mvsec import MVSECDepth
from HperRED.models import load_event_encoder_weight
from HperRED.models.build_depther_dav2 import build_dav2_depther, load_model_state_compat
from util.loss import SiLogLoss
from util.metric import eval_depth


LOGGER = logging.getLogger("mvsec_depth")


def parse_args():
    parser = argparse.ArgumentParser(description="HperRED DAv2 fine-tuning on MVSEC-Depth")
    parser.add_argument("--train-file", action="append", required=True)
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--save-path", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--arch", default="vits16", choices=["vits16", "vitb16", "vitl16"])
    parser.add_argument("--event-weight", required=True)
    parser.add_argument("--encoder-weight", default=None)
    parser.add_argument("--head-weight", default=None)
    parser.add_argument(
        "--no-head-weight",
        action="store_true",
        help="Do not load the default/pretrained metric depth head; initialize the task head randomly.",
    )
    parser.add_argument(
        "--protocol",
        default="full",
        choices=["full", "lp"],
        help="Depth protocol: full fine-tuning or linear probing on the complete train split.",
    )
    parser.add_argument("--epochs", default=120, type=int)
    parser.add_argument("--batch-size", default=40, type=int)
    parser.add_argument("--encoder-lr", default=2e-6, type=float)
    parser.add_argument("--decoder-lr", default=4e-6, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--scheduler-gamma", default=0.9, type=float)
    parser.add_argument("--scheduler-epoch", default=5, type=int)
    parser.add_argument("--grad-clip-norm", default=0.1, type=float)
    parser.add_argument("--grad-accum-steps", default=1, type=int)
    parser.add_argument(
        "--rmse-loss-weight",
        default=0.0,
        type=float,
        help="Optional auxiliary RMSE loss weight in metric depth space.",
    )
    parser.add_argument(
        "--l1-loss-weight",
        default=0.0,
        type=float,
        help="Optional auxiliary L1 loss weight in metric depth space.",
    )
    parser.add_argument(
        "--aux-depth-loss-normalizer",
        default=10.0,
        type=float,
        help="Normalize metric-depth auxiliary losses before weighting.",
    )
    parser.add_argument("--min-depth", default=0.1, type=float)
    parser.add_argument("--max-depth", default=30.0, type=float)
    parser.add_argument("--depth-scale", default=0.01, type=float)
    parser.add_argument("--width", default=346, type=int)
    parser.add_argument("--height", default=260, type=int)
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument(
        "--init-from-checkpoint",
        default=None,
        help="Load model weights from a checkpoint/state_dict, then start training with a fresh optimizer.",
    )
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument(
        "--freeze-base-model",
        action="store_true",
        help="Freeze the encoder and depth head, training only optional calibration parameters.",
    )
    parser.add_argument(
        "--learn-depth-calibration",
        action="store_true",
        help="Learn global output calibration pred = scale * pred + bias.",
    )
    parser.add_argument("--init-depth-scale", default=1.0, type=float)
    parser.add_argument("--init-depth-bias", default=0.0, type=float)
    parser.add_argument("--train-repeat-factor", default=1, type=int)
    parser.add_argument(
        "--early-stop-patience",
        default=0,
        type=int,
        help="Stop after this many validations without RMSE improvement; 0 disables early stopping.",
    )
    parser.add_argument("--data-parallel", action="store_true")
    parser.add_argument(
        "--eval-interval",
        default=0,
        type=int,
        help="Run validation every N train iterations; 0 keeps epoch-end validation.",
    )
    parser.add_argument(
        "--quick-eval-interval",
        default=0,
        type=int,
        help="Alias for eval-interval used by the shared depth protocol launcher.",
    )
    parser.add_argument("--quick-eval-max-samples", default=0, type=int)
    parser.add_argument("--quick-eval-sampling", default="prefix", choices=["prefix", "uniform"])
    parser.add_argument(
        "--quick-eval-full-trigger-rmse",
        default=0.0,
        type=float,
        help="Accepted for compatibility; MVSEC validation is always full.",
    )
    parser.add_argument(
        "--max-train-iters-per-epoch",
        default=0,
        type=int,
        help="Stop each training epoch after N iterations before validation; 0 uses all iterations.",
    )
    parser.add_argument("--quick-stop-rmse", default=0.0, type=float)
    parser.add_argument("--quick-stop-patience", default=0, type=int)
    parser.add_argument(
        "--full-eval-interval",
        default=1,
        type=int,
        help="Run full validation every N epochs; 1 keeps default epoch-end validation.",
    )
    return parser.parse_args()


class DepthCalibrationWrapper(nn.Module):
    def __init__(self, model, init_scale=1.0, init_bias=0.0, learn_calibration=False):
        super().__init__()
        self.model = model
        self.learn_calibration = learn_calibration
        if learn_calibration:
            self.depth_scale = nn.Parameter(torch.tensor(float(init_scale)))
            self.depth_bias = nn.Parameter(torch.tensor(float(init_bias)))
        else:
            self.register_buffer("depth_scale", torch.tensor(float(init_scale)))
            self.register_buffer("depth_bias", torch.tensor(float(init_bias)))

    @property
    def encoder(self):
        return self.model.encoder

    def forward(self, x):
        depth = self.model(x)
        return depth * self.depth_scale + self.depth_bias


def setup_logging(save_path, rank=0):
    save_path.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s][%(levelname)8s] %(message)s")

    if rank == 0:
        stream = logging.StreamHandler()
        stream.setFormatter(fmt)
        LOGGER.addHandler(stream)

    log_name = "train.log" if rank == 0 else f"train_rank{rank}.log"
    file_handler = logging.FileHandler(save_path / log_name, mode="a")
    file_handler.setFormatter(fmt)
    LOGGER.addHandler(file_handler)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def build_loaders(args):
    size = (args.width, args.height)
    trainset = MVSECDepth(args.train_file, "train", size=size, depth_scale=args.depth_scale)
    testset = MVSECDepth(args.test_file, "test", size=size, depth_scale=args.depth_scale)
    protocol_info = prepare_training_protocol(trainset, args)
    train_sampler = None
    train_batch_size = args.batch_size
    shuffle = True
    train_generator = build_generator(args.seed + getattr(args, "rank", 0))
    test_generator = build_generator(args.seed + 1000 + getattr(args, "rank", 0))
    if getattr(args, "distributed", False):
        if args.batch_size % args.world_size != 0:
            raise ValueError(f"batch_size={args.batch_size} must be divisible by world_size={args.world_size}")
        train_batch_size = args.batch_size // args.world_size
        train_sampler = DistributedSampler(
            trainset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )
        shuffle = False
    trainloader = DataLoader(
        trainset,
        batch_size=train_batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        generator=train_generator,
        worker_init_fn=seed_worker,
        pin_memory=True,
        num_workers=args.num_workers,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    testloader = DataLoader(
        testset,
        batch_size=1,
        shuffle=False,
        generator=test_generator,
        worker_init_fn=seed_worker,
        pin_memory=True,
        num_workers=max(1, args.num_workers // 2),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )
    return trainset, testset, trainloader, testloader, train_sampler, protocol_info


def prepare_training_protocol(trainset, args):
    if args.train_repeat_factor < 1:
        raise ValueError(f"train_repeat_factor must be >= 1, got {args.train_repeat_factor}")

    original = len(trainset.filelist)
    if args.train_repeat_factor > 1:
        trainset.filelist = trainset.filelist * args.train_repeat_factor

    return {
        "protocol": args.protocol,
        "original_samples": original,
        "selected_samples": original,
        "train_repeat_factor": args.train_repeat_factor,
        "effective_train_samples": len(trainset.filelist),
        "selected_fraction": 1.0,
    }


def average_metrics(results, nsamples):
    return {k: v / max(1, nsamples) for k, v in results.items()}


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    totals = {k: 0.0 for k in ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"]}
    nsamples = 0
    for sample in loader:
        image = sample["image"].to(device, non_blocking=True).float()
        depth = sample["depth"].to(device, non_blocking=True)[0]
        valid_mask = sample["valid_mask"].to(device, non_blocking=True)[0]

        pred = model(image)
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode="bilinear", align_corners=True)[0, 0]
        pred = pred.clamp(min=1e-6)
        valid_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
        if valid_mask.sum() < 10:
            continue

        cur = eval_depth(pred[valid_mask], depth[valid_mask])
        for key, value in cur.items():
            totals[key] += float(value)
        nsamples += 1
    return average_metrics(totals, nsamples), nsamples


def unwrap_model(model):
    if isinstance(model, (torch.nn.DataParallel, DistributedDataParallel)):
        return model.module
    return model


def save_checkpoint(path, model, optimizer, scheduler, epoch, best, args):
    checkpoint = {
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best": best,
        "args": vars(args),
    }
    torch.save(checkpoint, path)


def freeze_encoder_if_requested(model, args):
    should_freeze = args.freeze_encoder or args.freeze_base_model or args.protocol == "lp"
    if not should_freeze:
        return
    for name, param in model.named_parameters():
        if name.startswith("encoder.") or name.startswith("model.encoder."):
            param.requires_grad = False
    LOGGER.info("[freeze] encoder frozen for protocol=%s", args.protocol)


def freeze_base_model_if_requested(model, args):
    if not args.freeze_base_model:
        return
    for name, param in model.named_parameters():
        if name.startswith("model."):
            param.requires_grad = False
    LOGGER.info("[freeze] base model frozen; trainable calibration=%s", args.learn_depth_calibration)


def set_frozen_encoder_eval(model, args):
    if args.freeze_encoder or args.freeze_base_model or args.protocol == "lp":
        unwrap_model(model).encoder.eval()


def build_optimizer(model, args):
    base_model = unwrap_model(model)
    encoder_params = [
        p
        for n, p in base_model.named_parameters()
        if (n.startswith("encoder.") or n.startswith("model.encoder.")) and p.requires_grad
    ]
    calibration_params = [
        p
        for n, p in base_model.named_parameters()
        if n in {"depth_scale", "depth_bias"} and p.requires_grad
    ]
    decoder_params = [
        p
        for n, p in base_model.named_parameters()
        if not (n.startswith("encoder.") or n.startswith("model.encoder."))
        and n not in {"depth_scale", "depth_bias"}
        and p.requires_grad
    ]
    param_groups = []
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": args.encoder_lr, "name": "encoder"})
    if decoder_params:
        param_groups.append({"params": decoder_params, "lr": args.decoder_lr, "name": "decoder"})
    if calibration_params:
        param_groups.append({"params": calibration_params, "lr": args.decoder_lr, "name": "calibration"})
    if not param_groups:
        raise RuntimeError("No trainable parameters remain after applying protocol/freeze settings")
    LOGGER.info(
        "[optim] trainable encoder_params=%d decoder_params=%d calibration_params=%d groups=%s",
        sum(p.numel() for p in encoder_params),
        sum(p.numel() for p in decoder_params),
        sum(p.numel() for p in calibration_params),
        [group["name"] for group in param_groups],
    )
    return AdamW(param_groups, betas=(0.9, 0.999), weight_decay=args.weight_decay)


def get_group_lr(optimizer, name):
    for group in optimizer.param_groups:
        if group.get("name") == name:
            return group["lr"]
    return 0.0


def compute_depth_loss(pred, depth, mask, criterion, args):
    silog_loss = criterion(pred, depth, mask)
    loss = silog_loss
    loss_parts = {
        "silog": float(silog_loss.detach().item()),
        "rmse_aux": 0.0,
        "l1_aux": 0.0,
    }

    if args.rmse_loss_weight <= 0 and args.l1_loss_weight <= 0:
        return loss, loss_parts

    valid_pred = pred[mask]
    valid_depth = depth[mask]
    if valid_pred.numel() == 0:
        return loss, loss_parts

    normalizer = max(float(args.aux_depth_loss_normalizer), 1e-6)
    diff = valid_pred - valid_depth
    if args.rmse_loss_weight > 0:
        rmse_aux = torch.sqrt(torch.mean(diff.square()) + 1e-6) / normalizer
        loss = loss + float(args.rmse_loss_weight) * rmse_aux
        loss_parts["rmse_aux"] = float(rmse_aux.detach().item())
    if args.l1_loss_weight > 0:
        l1_aux = torch.mean(diff.abs()) / normalizer
        loss = loss + float(args.l1_loss_weight) * l1_aux
        loss_parts["l1_aux"] = float(l1_aux.detach().item())
    return loss, loss_parts


def setup_distributed(args):
    args.distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA")
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))
    return args


def is_main_process(args):
    return getattr(args, "rank", 0) == 0


def sync_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def main():
    args = parse_args()
    setup_distributed(args)
    save_path = Path(args.save_path).expanduser()
    setup_logging(save_path, args.rank)
    if args.auto_resume and args.resume is None:
        latest_checkpoint = save_path / "latest.pth"
        if latest_checkpoint.is_file():
            args.resume = str(latest_checkpoint)

    seed_everything(args.seed + getattr(args, "rank", 0))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(args.local_rank if args.distributed else 0)

    LOGGER.info("[config] %s", json.dumps(vars(args), indent=2, sort_keys=True))
    if args.eval_interval <= 0 and args.quick_eval_interval > 0:
        args.eval_interval = args.quick_eval_interval
        LOGGER.info("[quick_eval] using quick_eval_interval as eval_interval=%d", args.eval_interval)
    args.grad_accum_steps = max(1, int(args.grad_accum_steps))
    trainset, testset, trainloader, testloader, train_sampler, protocol_info = build_loaders(args)
    LOGGER.info("[data_protocol] %s", json.dumps(protocol_info, sort_keys=True))
    LOGGER.info(
        "[data] train_samples=%d test_samples=%d train_iters=%d batch_size_per_rank=%d grad_accum_steps=%d effective_batch_size=%d",
        len(trainset),
        len(testset),
        len(trainloader),
        trainloader.batch_size,
        args.grad_accum_steps,
        trainloader.batch_size * args.grad_accum_steps,
    )

    model = build_dav2_depther(
        arch=args.arch,
        max_depth=args.max_depth,
        encoder_weight=args.encoder_weight,
        head_weight=args.head_weight,
        load_head=not args.no_head_weight,
    )
    matched, skipped = load_event_encoder_weight(model, args.event_weight, strict=True)
    LOGGER.info("[load] event_weight=%s matched=%d skipped=%d", args.event_weight, matched, len(skipped))
    model = DepthCalibrationWrapper(
        model,
        init_scale=args.init_depth_scale,
        init_bias=args.init_depth_bias,
        learn_calibration=args.learn_depth_calibration,
    )
    if args.init_from_checkpoint:
        init_checkpoint = torch.load(args.init_from_checkpoint, map_location="cpu")
        init_state = init_checkpoint.get("model", init_checkpoint)
        load_model_state_compat(model, init_state)
        LOGGER.info("[init] init_from_checkpoint=%s", args.init_from_checkpoint)
    freeze_encoder_if_requested(model, args)
    freeze_base_model_if_requested(model, args)
    model = model.to(device)
    if args.data_parallel:
        if device.type != "cuda" or torch.cuda.device_count() < 2:
            raise RuntimeError("--data-parallel requires at least two visible CUDA devices")
        model = torch.nn.DataParallel(model)
        LOGGER.info("[parallel] DataParallel enabled devices=%d", torch.cuda.device_count())
    elif args.distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=True,
        )
        LOGGER.info("[parallel] DistributedDataParallel enabled rank=%d world_size=%d", args.rank, args.world_size)

    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.scheduler_gamma)
    criterion = SiLogLoss().to(device)
    trainable_params = [p for p in unwrap_model(model).parameters() if p.requires_grad]

    start_epoch = 0
    best = {"rmse": float("inf"), "epoch": -1}
    if args.resume:
        sync_distributed()
        checkpoint = torch.load(args.resume, map_location="cpu")
        required = {"model", "optimizer", "scheduler", "epoch", "best"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            missing = sorted(required - set(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
            raise RuntimeError(f"MVSEC depth resume checkpoint is incomplete; missing fields: {missing}")
        load_model_state_compat(unwrap_model(model), checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best = checkpoint["best"]
        LOGGER.info("[resume] %s start_epoch=%d best=%s", args.resume, start_epoch, best)

    global_step = start_epoch * len(trainloader)

    def validate_and_checkpoint(epoch, step, train_loss, reason):
        nonlocal best
        improved = False
        sync_distributed()
        if is_main_process(args):
            metrics, nsamples = evaluate(unwrap_model(model), testloader, device, args)
            LOGGER.info(
                "[Test: %d/%d] [Iter: %d] reason=%s nsamples=%d train_loss=%.4f metrics=%s",
                epoch + 1,
                args.epochs,
                step,
                reason,
                nsamples,
                train_loss,
                json.dumps(metrics, sort_keys=True),
            )

            if metrics["rmse"] < best["rmse"]:
                best = {"rmse": metrics["rmse"], "epoch": epoch, "global_step": step}
                save_checkpoint(save_path / "best.pth", model, optimizer, scheduler, epoch, best, args)
                torch.save(unwrap_model(model).state_dict(), save_path / "best_model_only.pth")
                LOGGER.info("[save] best updated: epoch=%d iter=%d rmse=%.6f", epoch + 1, step, metrics["rmse"])
                improved = True
            save_checkpoint(save_path / "latest.pth", model, optimizer, scheduler, epoch, best, args)
        if args.distributed:
            improved_tensor = torch.tensor([1 if improved else 0], device=device, dtype=torch.int64)
            dist.broadcast(improved_tensor, src=0)
            improved = bool(improved_tensor.item())
        sync_distributed()
        return improved

    no_improve_validations = 0
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        set_frozen_encoder_eval(model, args)
        total_loss = 0.0
        total_silog_loss = 0.0
        total_rmse_aux = 0.0
        total_l1_aux = 0.0
        should_break_epoch = False
        optimizer.zero_grad(set_to_none=True)
        for i, sample in enumerate(trainloader):
            image = sample["image"].to(device, non_blocking=True).float()
            depth = sample["depth"].to(device, non_blocking=True)
            valid_mask = sample["valid_mask"].to(device, non_blocking=True)

            pred = model(image).clamp(min=1e-6)
            mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
            loss, loss_parts = compute_depth_loss(pred, depth, mask, criterion, args)
            (loss / args.grad_accum_steps).backward()
            should_step = ((i + 1) % args.grad_accum_steps == 0) or ((i + 1) == len(trainloader))
            if should_step:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            total_loss += float(loss.item())
            total_silog_loss += loss_parts["silog"]
            total_rmse_aux += loss_parts["rmse_aux"]
            total_l1_aux += loss_parts["l1_aux"]
            if i % 20 == 0:
                LOGGER.info(
                    "[Train: %d/%d] [Iter: %d/%d] [Global: %d] loss=%.4f silog=%.4f rmse_aux=%.4f l1_aux=%.4f lr_encoder=%.8f lr_decoder=%.8f",
                    epoch + 1,
                    args.epochs,
                    i,
                    len(trainloader),
                    global_step,
                    loss.item(),
                    loss_parts["silog"],
                    loss_parts["rmse_aux"],
                    loss_parts["l1_aux"],
                    get_group_lr(optimizer, "encoder"),
                    get_group_lr(optimizer, "decoder"),
                )

            if should_step and args.eval_interval > 0 and global_step % args.eval_interval == 0:
                improved = validate_and_checkpoint(
                    epoch,
                    global_step,
                    total_loss / max(1, i + 1),
                    f"iter{args.eval_interval}",
                )
                no_improve_validations = 0 if improved else no_improve_validations + 1
                model.train()
                set_frozen_encoder_eval(model, args)
                if args.early_stop_patience > 0 and no_improve_validations >= args.early_stop_patience:
                    LOGGER.info(
                        "[early_stop] no RMSE improvement for %d validation(s); best=%s",
                        no_improve_validations,
                        best,
                    )
                    break

            if args.max_train_iters_per_epoch > 0 and (i + 1) >= args.max_train_iters_per_epoch:
                LOGGER.info(
                    "[max_train_iters] stopping epoch %d after %d/%d iterations for debug validation",
                    epoch + 1,
                    i + 1,
                    len(trainloader),
                )
                should_break_epoch = True
                break

        if (epoch + 1) % args.scheduler_epoch == 0:
            scheduler.step()

        should_epoch_eval = args.eval_interval <= 0 or should_break_epoch or (
            args.full_eval_interval > 0 and (epoch + 1) % args.full_eval_interval == 0
        )
        if should_epoch_eval:
            improved = validate_and_checkpoint(
                epoch,
                global_step,
                total_loss / max(1, len(trainloader)),
                "epoch",
            )
            no_improve_validations = 0 if improved else no_improve_validations + 1
        elif is_main_process(args):
            LOGGER.info(
                "[skip_full_eval] epoch=%d/%d full_eval_interval=%d best=%s silog=%.4f rmse_aux=%.4f l1_aux=%.4f",
                epoch + 1,
                args.epochs,
                args.full_eval_interval,
                best,
                total_silog_loss / max(1, len(trainloader)),
                total_rmse_aux / max(1, len(trainloader)),
                total_l1_aux / max(1, len(trainloader)),
            )
        if args.early_stop_patience > 0 and no_improve_validations >= args.early_stop_patience:
            LOGGER.info(
                "[early_stop] no RMSE improvement for %d validation(s); best=%s",
                no_improve_validations,
                best,
            )
            break

    if is_main_process(args):
        LOGGER.info("[done] best=%s", best)
    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
