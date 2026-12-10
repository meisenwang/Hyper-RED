import argparse
import json
import logging
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for path in (THIS_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dataset.dsec import DSECDepth
from HperRED.paths import DOWNSTREAM_DATA_ROOT, OUTPUT_ROOT, VFM_BEST_ROOT, default_checkpoint
from HperRED.models import load_event_encoder_weight
from HperRED.models.build_depther_dav2 import (
    DepthCalibrationWrapper,
    build_dav2_depther,
    load_model_state_compat,
)
from depth_defaults import build_optimizer, depth_argument_parser, set_depth_paths
from util.loss import SiLogLoss, compute_depth_loss
from util.metric import eval_depth


LOGGER = logging.getLogger("dsec_depth")


def parse_args(argv=None):
    parser, selected = depth_argument_parser("dsec", argv)
    parser.add_argument("--train-file", action="append")
    parser.add_argument("--test-file")
    parser.add_argument("--save-path")
    parser.add_argument("--experiment-id")
    parser.add_argument("--event-weight")
    parser.add_argument("--encoder-weight", default=None)
    parser.add_argument("--head-weight", default=None)
    head_init = parser.add_mutually_exclusive_group()
    head_init.add_argument(
        "--no-head-weight",
        action="store_true",
        help="Do not load the default/pretrained metric depth head; initialize the task head randomly.",
    )
    head_init.add_argument("--load-head-weight", dest="no_head_weight", action="store_false")
    parser.set_defaults(no_head_weight=None)
    parser.add_argument("--event-root", help="Event sequence root for bundled splits; labels use the shared DSEC depth root.")
    parser.add_argument("--continuation-epoch", default=0, type=int,
                        help="Resume from latest.pth after this many completed epochs; 0 disables.")
    parser.add_argument("--continuation-patience", type=int,
                        help="Early-stop patience for the resumed stage.")
    parser.add_argument("--continuation-full-trigger-rmse", type=float,
                        help="Quick-to-full evaluation threshold for the resumed stage.")
    parser.add_argument(
        "--predecessor-boundary", nargs=2, type=int, metavar=("EPOCH", "BATCH"),
        help="Save the predecessor at this one-based epoch and batch, then resume at the next epoch.",
    )
    parser.add_argument("--epochs", default=170, type=int)
    parser.add_argument("--batch-size", default=12, type=int)
    parser.add_argument(
        "--grad-accum-steps",
        default=1,
        type=int,
        help="Accumulate gradients over this many mini-batches before each optimizer step.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use CUDA autocast mixed precision to reduce memory usage.",
    )
    parser.add_argument(
        "--amp-dtype",
        default="fp16",
        choices=["fp16", "bf16"],
        help="Autocast dtype used when --amp is enabled.",
    )
    parser.add_argument("--encoder-lr", default=1e-6, type=float)
    parser.add_argument("--decoder-lr", default=2e-6, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--scheduler-gamma", default=0.9, type=float)
    parser.add_argument("--scheduler-epoch", default=5, type=int)
    parser.add_argument("--grad-clip-norm", default=0.1, type=float)
    parser.add_argument(
        "--rmse-loss-weight",
        default=0.0,
        type=float,
        help="Optional auxiliary RMSE loss weight in metric depth space; 0 keeps the paper/default SiLog-only loss.",
    )
    parser.add_argument(
        "--l1-loss-weight",
        default=0.0,
        type=float,
        help="Optional auxiliary L1 loss weight in metric depth space; 0 keeps the paper/default SiLog-only loss.",
    )
    parser.add_argument(
        "--aux-depth-loss-normalizer",
        default=10.0,
        type=float,
        help="Normalize metric-depth auxiliary losses before weighting so small weights are comparable to SiLog.",
    )
    parser.add_argument(
        "--sample-wise-aux-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compute RMSE and L1 per frame before averaging across the batch.",
    )
    parser.add_argument("--min-depth", default=0.1, type=float)
    parser.add_argument("--max-depth", default=80.0, type=float)
    parser.add_argument("--disparity-scale", default=1.0 / 256.0, type=float)
    parser.add_argument("--width", default=640, type=int)
    parser.add_argument("--height", default=480, type=int)
    parser.add_argument(
        "--random-horizontal-flip-prob", default=0.0, type=float,
        help="Training-only probability of flipping the event image and depth together.",
    )
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", default=0, type=int)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume", help="Continue from a complete training checkpoint.")
    resume.add_argument("--no-resume", dest="resume", action="store_const", const="",
                        help="Start without the historical checkpoint or automatic resumption.")
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--early-stop-patience",
        default=0,
        type=int,
        help="Stop after this many validations without RMSE improvement; 0 disables early stopping.",
    )
    parser.add_argument(
        "--quick-eval-interval",
        default=0,
        type=int,
        help="Run a lightweight validation every N train iterations; 0 disables quick validation.",
    )
    parser.add_argument(
        "--quick-eval-max-samples",
        default=0,
        type=int,
        help="Maximum validation samples for quick validation; 0 uses the full validation set.",
    )
    parser.add_argument(
        "--quick-eval-sampling",
        default="prefix",
        choices=["prefix", "uniform"],
        help="Sample prefix or uniformly spaced validation samples for quick validation.",
    )
    parser.add_argument(
        "--quick-eval-full-trigger-rmse",
        default=0.0,
        type=float,
        help="If quick RMSE is below this value, immediately run a full validation; 0 disables the trigger.",
    )
    parser.add_argument(
        "--full-eval-interval",
        default=1,
        type=int,
        help="Run full validation every N epochs; 1 keeps default epoch-end validation.",
    )
    parser.add_argument(
        "--data-parallel",
        action="store_true",
        help="Use torch.nn.DataParallel over all visible CUDA devices.",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Use torch.nn.parallel.DistributedDataParallel. Usually launched with torchrun.",
    )
    parser.add_argument(
        "--local-rank",
        default=int(os.environ.get("LOCAL_RANK", 0)),
        type=int,
        help="Local rank supplied by torchrun.",
    )
    if selected.arch == "vits16":
        parser.set_defaults(continuation_epoch=120)
    if selected.arch == "vitl16":
        encoder = Path("pretraining/vitl16_rerun_20261202/checkpoints/vitl16_Event_Encoder_EP13.pth")
        parser.set_defaults(
            experiment_id="vitl16_full_rectified_rmse020",
            event_weight=str(default_checkpoint(VFM_BEST_ROOT / encoder, OUTPUT_ROOT / encoder)),
            epochs=60, batch_size=4, encoder_lr=1.6e-6, decoder_lr=2e-5,
            weight_decay=8e-4, scheduler_gamma=0.985, scheduler_epoch=1,
            rmse_loss_weight=0.20, l1_loss_weight=0.05, seed=45, amp=True,
            sample_wise_aux_loss=True, random_horizontal_flip_prob=0.50,
            early_stop_patience=None, quick_eval_interval=400, quick_eval_max_samples=1024,
            quick_eval_sampling="uniform", quick_eval_full_trigger_rmse=None, auto_resume=False, continuation_epoch=7,
            predecessor_boundary=[3, 2800],
        )
    args = parser.parse_args(argv)
    if not 0.0 <= args.random_horizontal_flip_prob <= 1.0:
        parser.error("--random-horizontal-flip-prob must be between 0 and 1")
    large = args.arch == "vitl16"
    if args.continuation_patience is None:
        args.continuation_patience = 10 if args.early_stop_patience is None else args.early_stop_patience
    if args.continuation_full_trigger_rmse is None:
        args.continuation_full_trigger_rmse = (
            0.0 if args.quick_eval_full_trigger_rmse is None else args.quick_eval_full_trigger_rmse
        )
    if args.early_stop_patience is None:
        args.early_stop_patience = 20
    if args.quick_eval_full_trigger_rmse is None:
        args.quick_eval_full_trigger_rmse = 3.72
    if args.no_head_weight is None:
        args.no_head_weight = large and args.head_weight is None
    if args.predecessor_boundary and min(args.predecessor_boundary) < 1:
        parser.error("--predecessor-boundary requires a positive epoch and batch")
    if args.resume == "":
        args.resume = None
        args.auto_resume = False
        args.predecessor_boundary = None
        args.continuation_epoch = 0
    if args.resume:
        args.predecessor_boundary = None
    uses_bundled_splits = args.train_file is None or args.test_file is None
    if uses_bundled_splits and args.event_root is None:
        rectified = DOWNSTREAM_DATA_ROOT / "dsec-depth-rectified"
        args.event_root = str(rectified)
        # Before the raw rebuild, the rectified inputs occupied the canonical directory.
        if not rectified.is_dir():
            canonical = DOWNSTREAM_DATA_ROOT / "dsec-depth"
            sequence = canonical / "thun_00_a/events"
            for layout in ("event_repr", "wang_repr"):
                manifest = sequence / layout / "wang_repr_manifest.json"
                if manifest.is_file():
                    with manifest.open(encoding="utf-8") as handle:
                        if json.load(handle).get("rectified_events") is True:
                            args.event_root = str(canonical)
                    break
    set_depth_paths(args, "dsec", load_head=not args.no_head_weight)
    return args


def setup_logging(save_path, rank=0):
    save_path.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    if rank != 0:
        LOGGER.addHandler(logging.NullHandler())
        return
    fmt = logging.Formatter("[%(asctime)s][%(levelname)8s] %(message)s")

    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    LOGGER.addHandler(stream)

    file_handler = logging.FileHandler(save_path / "train.log", mode="a")
    file_handler.setFormatter(fmt)
    LOGGER.addHandler(file_handler)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed_if_needed(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    args.world_size = world_size
    args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    if not args.distributed and world_size <= 1:
        return

    args.distributed = True
    if args.data_parallel:
        raise ValueError("--distributed and --data-parallel cannot be used together")
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available")
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    args.rank = dist.get_rank()
    args.world_size = dist.get_world_size()


def is_main_process(args):
    return args.rank == 0


def broadcast_object(obj, args):
    if not args.distributed:
        return obj
    payload = [obj if is_main_process(args) else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def barrier_if_distributed(args):
    if args.distributed:
        dist.barrier()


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
    trainset = DSECDepth(
        args.train_file,
        "train",
        size=size,
        disparity_scale=args.disparity_scale,
        event_root=args.event_root,
        random_horizontal_flip_prob=args.random_horizontal_flip_prob,
    )
    testset = DSECDepth(args.test_file, "test", size=size, disparity_scale=args.disparity_scale,
                        event_root=args.event_root)
    train_sampler = None
    if args.distributed:
        train_sampler = DistributedSampler(
            trainset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )
    process_seed = args.seed + args.rank
    train_generator = build_generator(process_seed)
    test_generator = build_generator(process_seed + 1000)
    trainloader = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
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
    return trainset, testset, trainloader, testloader


def average_metrics(results, nsamples):
    return {k: v / max(1, nsamples) for k, v in results.items()}


def amp_dtype_from_args(args):
    if args.amp_dtype == "bf16":
        return torch.bfloat16
    return torch.float16


def autocast_context(device, args):
    if not args.amp or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype_from_args(args))


@torch.no_grad()
def evaluate(model, loader, device, args, max_samples=0):
    model.eval()
    totals = {k: 0.0 for k in ["d1", "d2", "d3", "abs_rel", "sq_rel", "rmse", "rmse_log", "log10", "silog"]}
    nsamples = 0
    for sample in loader:
        image = sample["image"].to(device, non_blocking=True).float()
        depth = sample["depth"].to(device, non_blocking=True)[0]
        valid_mask = sample["valid_mask"].to(device, non_blocking=True)[0]

        with autocast_context(device, args):
            pred = model(image)
        pred = pred.float()
        pred = F.interpolate(pred[:, None], depth.shape[-2:], mode="bilinear", align_corners=True)[0, 0]
        pred = pred.clamp(min=1e-6)
        valid_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
        if valid_mask.sum() < 10:
            continue

        cur = eval_depth(pred[valid_mask], depth[valid_mask])
        for key, value in cur.items():
            totals[key] += float(value)
        nsamples += 1
        if max_samples > 0 and nsamples >= max_samples:
            break
    return average_metrics(totals, nsamples), nsamples


def uniform_indices(length, nsamples):
    if nsamples <= 0 or nsamples >= length:
        return list(range(length))
    if nsamples == 1:
        return [0]
    step = (length - 1) / (nsamples - 1)
    return sorted({round(i * step) for i in range(nsamples)})


def build_quickloader(testset, args):
    if args.quick_eval_interval <= 0:
        return None
    if args.quick_eval_sampling != "uniform" or args.quick_eval_max_samples <= 0:
        LOGGER.info(
            "[quick_eval] sampling=prefix max_samples=%d",
            args.quick_eval_max_samples,
        )
        return None

    indices = uniform_indices(len(testset), args.quick_eval_max_samples)
    quickset = Subset(testset, indices)
    LOGGER.info(
        "[quick_eval] sampling=uniform requested=%d selected=%d test_samples=%d",
        args.quick_eval_max_samples,
        len(indices),
        len(testset),
    )
    return DataLoader(
        quickset,
        batch_size=1,
        shuffle=False,
        generator=build_generator(args.seed + 2000 + args.rank),
        worker_init_fn=seed_worker,
        pin_memory=True,
        num_workers=max(1, args.num_workers // 2),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )


def log_full_validation(
    model,
    testloader,
    device,
    args,
    save_path,
    optimizer,
    scheduler,
    epoch,
    best,
    train_loss,
    tag_extra="",
):
    metrics, nsamples = evaluate(unwrap_model(model), testloader, device, args)
    tag = f"[Test: {epoch + 1}/{args.epochs}]"
    if tag_extra:
        tag = f"{tag} {tag_extra}"
    LOGGER.info(
        "%s nsamples=%d train_loss=%.4f metrics=%s",
        tag,
        nsamples,
        train_loss,
        json.dumps(metrics, sort_keys=True),
    )

    improved = metrics["rmse"] < best["rmse"]
    if improved:
        best = {"rmse": metrics["rmse"], "epoch": epoch}
        save_checkpoint(save_path / "best.pth", model, optimizer, scheduler, epoch, best, args)
        torch.save(unwrap_model(model).state_dict(), save_path / "best_model_only.pth")
        LOGGER.info("[save] Test best updated: epoch=%d rmse=%.6f", epoch + 1, metrics["rmse"])
    return best, improved, metrics, nsamples


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best,
    args,
    global_optimizer_step=0,
):
    checkpoint = {
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best": best,
        "args": vars(args),
        "global_optimizer_step": int(global_optimizer_step),
    }
    torch.save(checkpoint, path)


def unwrap_model(model):
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return model.module
    return model


def train(args):
    init_distributed_if_needed(args)
    save_path = Path(args.save_path).expanduser()
    setup_logging(save_path, rank=args.rank)
    if args.auto_resume and args.resume is None:
        latest_checkpoint = save_path / "latest.pth"
        if latest_checkpoint.is_file():
            args.resume = str(latest_checkpoint)
    if args.resume and not Path(args.resume).expanduser().is_file():
        raise FileNotFoundError(
            f"Depth resume checkpoint not found: {args.resume}. "
            "Supply the historical checkpoint with --resume PATH or use --no-resume to start fresh."
        )
    if args.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {args.grad_accum_steps}")
    seed_everything(args.seed + args.rank)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.distributed and torch.cuda.is_available():
        device = torch.device("cuda", args.local_rank)
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)

    LOGGER.info("[config] %s", json.dumps(vars(args), indent=2, sort_keys=True))
    trainset, testset, trainloader, testloader = build_loaders(args)
    quickloader = build_quickloader(testset, args)
    LOGGER.info("[data] train_samples=%d test_samples=%d train_iters=%d", len(trainset), len(testset), len(trainloader))

    model = build_dav2_depther(
        arch=args.arch,
        max_depth=args.max_depth,
        encoder_weight=args.encoder_weight,
        head_weight=args.head_weight,
        load_head=not args.no_head_weight,
    )
    matched, skipped = load_event_encoder_weight(model, args.event_weight, strict=True)
    LOGGER.info("[load] event_weight=%s matched=%d skipped=%d", args.event_weight, matched, len(skipped))
    model = DepthCalibrationWrapper(model).to(device)
    if args.data_parallel:
        if device.type != "cuda":
            raise RuntimeError("--data-parallel requires CUDA")
        if torch.cuda.device_count() < 2:
            LOGGER.warning("[parallel] --data-parallel requested but only one CUDA device is visible")
        else:
            model = nn.DataParallel(model)
            LOGGER.info("[parallel] DataParallel enabled device_count=%d", torch.cuda.device_count())
    if args.distributed:
        if device.type != "cuda":
            raise RuntimeError("--distributed requires CUDA")
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            find_unused_parameters=True,
        )
        LOGGER.info(
            "[parallel] DistributedDataParallel enabled rank=%d world_size=%d local_rank=%d",
            args.rank,
            args.world_size,
            args.local_rank,
        )

    optimizer = build_optimizer(unwrap_model(model), args)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.scheduler_gamma)
    criterion = SiLogLoss().to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda" and args.amp_dtype == "fp16")

    start_epoch = 0
    best = {"rmse": float("inf"), "epoch": -1}
    global_optimizer_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        required = {"model", "optimizer", "scheduler", "epoch", "best"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            missing = sorted(required - set(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
            raise RuntimeError(f"DSEC depth resume checkpoint is incomplete; missing fields: {missing}")
        load_model_state_compat(unwrap_model(model), checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best = checkpoint["best"]
        if "global_optimizer_step" in checkpoint:
            global_optimizer_step = int(checkpoint["global_optimizer_step"])
        else:
            # The original S/B full-training states stored the step in AdamW only.
            global_optimizer_step = max(
                (int(state.get("step", 0)) for state in checkpoint["optimizer"]["state"].values()),
                default=0,
            )
        LOGGER.info("[resume] %s start_epoch=%d best=%s", args.resume, start_epoch, best)
        if 0 < args.continuation_epoch <= start_epoch:
            args.early_stop_patience = args.continuation_patience
            args.quick_eval_full_trigger_rmse = args.continuation_full_trigger_rmse
            LOGGER.info("[resume] continuation patience=%d quick_eval_full_trigger_rmse=%g",
                        args.early_stop_patience, args.quick_eval_full_trigger_rmse)

    no_improve_validations = 0
    if args.resume and args.early_stop_patience > 0:
        best_epoch = int(best["epoch"])
        if best_epoch >= 0:
            no_improve_validations = max(0, start_epoch - best_epoch - 1)
            LOGGER.info(
                "[resume] restored_no_improve_validations=%d best_epoch=%d start_epoch=%d",
                no_improve_validations,
                best_epoch,
                start_epoch,
            )
    if args.early_stop_patience > 0 and no_improve_validations >= args.early_stop_patience:
        LOGGER.info(
            "[early_stop] no RMSE improvement for %d validation(s); best=%s",
            no_improve_validations,
            best,
        )
        LOGGER.info("[done] best=%s", best)
        return

    for epoch in range(start_epoch, args.epochs):
        if args.distributed and isinstance(trainloader.sampler, DistributedSampler):
            trainloader.sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        total_silog_loss = 0.0
        total_rmse_aux = 0.0
        total_l1_aux = 0.0
        optimizer.zero_grad(set_to_none=True)
        for i, sample in enumerate(trainloader):
            image = sample["image"].to(device, non_blocking=True).float()
            depth = sample["depth"].to(device, non_blocking=True)
            valid_mask = sample["valid_mask"].to(device, non_blocking=True)

            mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
            with autocast_context(device, args):
                pred = model(image)
            pred = pred.float().clamp(min=1e-6)
            loss, loss_parts = compute_depth_loss(
                pred, depth, mask, criterion, args, sample_wise=args.sample_wise_aux_loss
            )
            step_loss = loss / args.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(step_loss).backward()
            else:
                step_loss.backward()
            should_step = ((i + 1) % args.grad_accum_steps == 0) or (i + 1 == len(trainloader))
            if should_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_optimizer_step += 1

            total_loss += float(loss.item())
            total_silog_loss += loss_parts["silog"]
            total_rmse_aux += loss_parts["rmse_aux"]
            total_l1_aux += loss_parts["l1_aux"]
            if i % 20 == 0:
                LOGGER.info(
                    "[Train: %d/%d] [Iter: %d/%d] loss=%.4f silog=%.4f rmse_aux=%.4f l1_aux=%.4f lr_encoder=%.8f lr_decoder=%.8f",
                    epoch + 1,
                    args.epochs,
                    i,
                    len(trainloader),
                    loss.item(),
                    loss_parts["silog"],
                    loss_parts["rmse_aux"],
                    loss_parts["l1_aux"],
                    optimizer.param_groups[0]["lr"],
                    optimizer.param_groups[1]["lr"],
                )

            full_metrics = None
            if args.quick_eval_interval > 0 and (i + 1) % args.quick_eval_interval == 0:
                train_loss_so_far = total_loss / max(1, i + 1)
                barrier_if_distributed(args)
                if is_main_process(args):
                    eval_loader = quickloader if quickloader is not None else testloader
                    max_samples = 0 if quickloader is not None else args.quick_eval_max_samples
                    metrics, nsamples = evaluate(
                        unwrap_model(model),
                        eval_loader,
                        device,
                        args,
                        max_samples=max_samples,
                    )
                    LOGGER.info(
                        "[QuickTest: %d/%d] [Iter: %d/%d] nsamples=%d train_loss=%.4f silog=%.4f rmse_aux=%.4f l1_aux=%.4f metrics=%s",
                        epoch + 1,
                        args.epochs,
                        i + 1,
                        len(trainloader),
                        nsamples,
                        train_loss_so_far,
                        total_silog_loss / max(1, i + 1),
                        total_rmse_aux / max(1, i + 1),
                        total_l1_aux / max(1, i + 1),
                        json.dumps(metrics, sort_keys=True),
                    )
                model.train()

                if is_main_process(args):
                    should_run_full = (
                        args.quick_eval_full_trigger_rmse > 0
                        and metrics["rmse"] < args.quick_eval_full_trigger_rmse
                    )
                    if should_run_full:
                        best, improved, full_metrics, _ = log_full_validation(
                            model,
                            testloader,
                            device,
                            args,
                            save_path,
                            optimizer,
                            scheduler,
                            epoch,
                            best,
                            train_loss_so_far,
                            tag_extra=f"[Iter: {i + 1}/{len(trainloader)}] reason=quick_trigger",
                        )
                        no_improve_validations = 0 if improved else no_improve_validations + 1
                        save_checkpoint(
                            save_path / "latest.pth",
                            model,
                            optimizer,
                            scheduler,
                            epoch,
                            best,
                            args,
                            global_optimizer_step=global_optimizer_step,
                        )
                        model.train()
                control = {
                    "best": best,
                    "no_improve_validations": no_improve_validations,
                }
                control = broadcast_object(control, args)
                best = control["best"]
                no_improve_validations = control["no_improve_validations"]

            if args.predecessor_boundary == [epoch + 1, i + 1] and epoch + 1 < args.epochs:
                # The archived run saved mid-epoch, before its scheduler step, and resumed at the next epoch.
                predecessor = save_path / "predecessor" / "restart.pth"
                if is_main_process(args):
                    if full_metrics is None:
                        full_metrics, _ = evaluate(unwrap_model(model), testloader, device, args)
                    boundary_best = {"rmse": float(full_metrics["rmse"]), "epoch": epoch}
                    predecessor.parent.mkdir(parents=True, exist_ok=True)
                    save_checkpoint(
                        predecessor, model, optimizer, scheduler, epoch, boundary_best, args,
                    )
                    LOGGER.info("[resume] generated predecessor at epoch %d batch %d: %s", epoch + 1, i + 1, predecessor)
                if args.distributed:
                    dist.barrier()
                    dist.destroy_process_group()
                return predecessor

        if (epoch + 1) % args.scheduler_epoch == 0:
            scheduler.step()

        should_full_eval = args.full_eval_interval > 0 and (
            (epoch + 1) % args.full_eval_interval == 0 or epoch + 1 == args.epochs
        )
        if should_full_eval:
            barrier_if_distributed(args)
            if is_main_process(args):
                best, improved, _, _ = log_full_validation(
                    model,
                    testloader,
                    device,
                    args,
                    save_path,
                    optimizer,
                    scheduler,
                    epoch,
                    best,
                    total_loss / max(1, len(trainloader)),
                )
                no_improve_validations = 0 if improved else no_improve_validations + 1
            control = broadcast_object(
                {"best": best, "no_improve_validations": no_improve_validations},
                args,
            )
            best = control["best"]
            no_improve_validations = control["no_improve_validations"]
        else:
            LOGGER.info(
                "[skip_full_eval] epoch=%d/%d full_eval_interval=%d best=%s",
                epoch + 1,
                args.epochs,
                args.full_eval_interval,
                best,
            )
        if is_main_process(args):
            save_checkpoint(
                save_path / "latest.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                best,
                args,
                global_optimizer_step=global_optimizer_step,
            )

        if args.early_stop_patience > 0 and no_improve_validations >= args.early_stop_patience:
            LOGGER.info(
                "[early_stop] no RMSE improvement for %d validation(s); best=%s",
                no_improve_validations,
                best,
            )
            break
        if args.continuation_epoch == epoch + 1 and epoch + 1 < args.epochs:
            if args.distributed:
                dist.barrier()
                dist.destroy_process_group()
            return save_path / "latest.pth"

    LOGGER.info("[done] best=%s", best)
    if args.distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main():
    args = parse_args()
    checkpoint = train(args)
    while checkpoint is not None:
        args.resume = str(checkpoint)
        args.predecessor_boundary = None
        checkpoint = train(args)


if __name__ == "__main__":
    main()
