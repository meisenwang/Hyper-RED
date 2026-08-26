import argparse
import copy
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
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for path in (THIS_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dataset.dsec import DSECDepth
from HperRED.models import load_event_encoder_weight
from HperRED.models.build_depther_dav2 import build_dav2_depther, load_model_state_compat
from util.loss import SiLogLoss
from util.metric import eval_depth


LOGGER = logging.getLogger("dsec_depth")


def parse_args():
    parser = argparse.ArgumentParser(description="HperRED DAv2 fine-tuning on DSEC-Depth")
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
    parser.add_argument("--batch-size", default=12, type=int)
    parser.add_argument(
        "--grad-accum-steps",
        default=1,
        type=int,
        help="Accumulate gradients over this many mini-batches before each optimizer step.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA autocast mixed precision to reduce memory usage.",
    )
    parser.add_argument(
        "--amp-dtype",
        default="fp16",
        choices=["fp16", "bf16"],
        help="Autocast dtype used when --amp is enabled.",
    )
    parser.add_argument("--encoder-lr", default=1e-6, type=float)
    parser.add_argument(
        "--encoder-patch-lr-multiplier",
        default=1.0,
        type=float,
        help=(
            "Learning-rate multiplier for encoder patch_embed parameters. "
            "Values above 1 can accelerate adaptation to a changed input representation."
        ),
    )
    parser.add_argument(
        "--encoder-layer-lr-decay",
        default=1.0,
        type=float,
        help=(
            "Layer-wise LR decay for ViT encoder blocks. 1.0 keeps a single encoder LR; "
            "values below 1.0 use lower LR for earlier blocks and encoder tokens/patch embed."
        ),
    )
    parser.add_argument("--decoder-lr", default=2e-6, type=float)
    parser.add_argument(
        "--calibration-lr",
        default=None,
        type=float,
        help="Learning rate for optional depth scale/bias calibration; defaults to decoder lr.",
    )
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument(
        "--no-weight-decay-on-norm-bias",
        action="store_true",
        help="Apply zero AdamW weight decay to bias, norm, token, and positional parameters.",
    )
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
        action="store_true",
        help="Compute auxiliary RMSE/L1 per sample before averaging, matching validation sample averaging more closely.",
    )
    parser.add_argument("--min-depth", default=0.1, type=float)
    parser.add_argument("--max-depth", default=80.0, type=float)
    parser.add_argument(
        "--model-max-depth",
        default=None,
        type=float,
        help="Depth scale used inside the DPT head; defaults to --max-depth while keeping train/eval masks unchanged.",
    )
    parser.add_argument("--disparity-scale", default=1.0 / 256.0, type=float)
    parser.add_argument("--width", default=640, type=int)
    parser.add_argument("--height", default=480, type=int)
    parser.add_argument(
        "--random-horizontal-flip-prob",
        default=0.0,
        type=float,
        help="Random horizontal flip probability for training samples only; 0 disables augmentation.",
    )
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
        "--freeze-encoder-blocks",
        default=0,
        type=int,
        help="Freeze patch embedding and the first N encoder transformer blocks; 0 disables partial freezing.",
    )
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
    parser.add_argument(
        "--model-ema-decay",
        default=0.0,
        type=float,
        help="Maintain an exponential moving average of trainable model weights and evaluate/save it; 0 disables EMA.",
    )
    parser.add_argument(
        "--model-ema-start-step",
        default=0,
        type=int,
        help="Start EMA updates after this many optimizer steps; the EMA copy is reset to current weights at that step.",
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
        "--max-train-iters-per-epoch",
        default=0,
        type=int,
        help="Debug/tuning mode: stop each training epoch after N iterations before epoch-end validation; 0 uses all iterations.",
    )
    parser.add_argument(
        "--quick-stop-rmse",
        default=0.0,
        type=float,
        help="Debug/tuning mode: stop when quick validation RMSE stays above this value; 0 disables it.",
    )
    parser.add_argument(
        "--quick-stop-patience",
        default=0,
        type=int,
        help="Number of bad quick validations before quick-stop; 0 disables quick-stop.",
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
    return int(getattr(args, "rank", 0)) == 0


def broadcast_object(obj, args):
    if not getattr(args, "distributed", False):
        return obj
    payload = [obj if is_main_process(args) else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def barrier_if_distributed(args):
    if getattr(args, "distributed", False):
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
        random_horizontal_flip_prob=args.random_horizontal_flip_prob,
    )
    testset = DSECDepth(args.test_file, "test", size=size, disparity_scale=args.disparity_scale)
    protocol_info = prepare_training_protocol(trainset, args)
    train_sampler = None
    if getattr(args, "distributed", False):
        train_sampler = DistributedSampler(
            trainset,
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )
    process_seed = args.seed + int(getattr(args, "rank", 0))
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
    return trainset, testset, trainloader, testloader, protocol_info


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
        generator=build_generator(args.seed + 2000 + int(getattr(args, "rank", 0))),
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
    tag_name="Test",
    checkpoint_name="best.pth",
    model_only_name="best_model_only.pth",
):
    metrics, nsamples = evaluate(unwrap_model(model), testloader, device, args)
    tag = f"[{tag_name}: {epoch + 1}/{args.epochs}]"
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
        save_checkpoint(save_path / checkpoint_name, model, optimizer, scheduler, epoch, best, args)
        torch.save(unwrap_model(model).state_dict(), save_path / model_only_name)
        LOGGER.info("[save] %s best updated: epoch=%d rmse=%.6f", tag_name, epoch + 1, metrics["rmse"])
    return best, improved, metrics, nsamples


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best,
    args,
    ema_model=None,
    best_ema=None,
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
    if ema_model is not None:
        checkpoint["ema_model"] = unwrap_model(ema_model).state_dict()
        checkpoint["best_ema"] = best_ema if best_ema is not None else {"rmse": float("inf"), "epoch": -1}
    torch.save(checkpoint, path)


def unwrap_model(model):
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        return model.module
    return model


def build_ema_model(model, args, device):
    if args.model_ema_decay <= 0:
        return None
    ema_model = copy.deepcopy(unwrap_model(model)).to(device)
    ema_model.eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)
    LOGGER.info(
        "[ema] enabled decay=%.6f start_step=%d",
        args.model_ema_decay,
        args.model_ema_start_step,
    )
    return ema_model


@torch.no_grad()
def reset_ema_model(ema_model, model):
    ema_model.load_state_dict(unwrap_model(model).state_dict(), strict=True)


@torch.no_grad()
def update_ema_model(ema_model, model, decay):
    model_state = unwrap_model(model).state_dict()
    ema_state = ema_model.state_dict()
    for name, ema_value in ema_state.items():
        model_value = model_state[name].detach()
        if torch.is_floating_point(ema_value):
            ema_value.mul_(decay).add_(model_value, alpha=1.0 - decay)
        else:
            ema_value.copy_(model_value)


def freeze_encoder_if_requested(model, args):
    should_freeze = args.freeze_encoder or args.freeze_base_model or args.protocol == "lp"
    if not should_freeze:
        return
    for name, param in model.named_parameters():
        if name.startswith("encoder.") or name.startswith("model.encoder."):
            param.requires_grad = False
    LOGGER.info("[freeze] encoder frozen for protocol=%s", args.protocol)


def freeze_encoder_blocks_if_requested(model, args):
    nblocks = max(0, int(args.freeze_encoder_blocks))
    if nblocks <= 0 or args.freeze_encoder or args.freeze_base_model or args.protocol == "lp":
        return
    frozen_params = 0
    frozen_tensors = 0
    prefixes = ["encoder.", "model.encoder."]
    for name, param in model.named_parameters():
        stripped = None
        for prefix in prefixes:
            if name.startswith(prefix):
                stripped = name[len(prefix):]
                break
        if stripped is None:
            continue
        freeze = stripped.startswith(("cls_token", "storage_tokens", "mask_token", "patch_embed."))
        if not freeze and stripped.startswith("blocks."):
            parts = stripped.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                freeze = int(parts[1]) < nblocks
        if freeze:
            param.requires_grad = False
            frozen_params += param.numel()
            frozen_tensors += 1
    LOGGER.info(
        "[freeze] encoder partial freeze blocks=%d tensors=%d params=%d",
        nblocks,
        frozen_tensors,
        frozen_params,
    )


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


ENCODER_PREFIXES = ("encoder.", "model.encoder.", "module.encoder.", "module.model.encoder.")


def strip_encoder_prefix(name):
    for prefix in ENCODER_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return None


def encoder_layer_id(name, num_blocks):
    stripped = strip_encoder_prefix(name)
    if stripped is None:
        return num_blocks

    if stripped.startswith("blocks."):
        parts = stripped.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            return int(parts[1]) + 1
    return 0


def infer_encoder_num_blocks(model):
    max_block = -1
    for name, _ in model.named_parameters():
        stripped = strip_encoder_prefix(name)
        if stripped is None or not stripped.startswith("blocks."):
            continue
        parts = stripped.split(".")
        if len(parts) > 1 and parts[1].isdigit():
            max_block = max(max_block, int(parts[1]))
    return max_block + 1


def is_encoder_patch_parameter(name):
    stripped = strip_encoder_prefix(name)
    return stripped is not None and stripped.startswith("patch_embed.")


def should_skip_weight_decay(name, param):
    lowered = name.lower()
    if param.ndim <= 1 or lowered.endswith(".bias"):
        return True
    skip_markers = (
        "norm",
        "ln",
        "bn",
        "bias",
        "token",
        "pos_embed",
        "position",
        "relative_position",
    )
    return any(marker in lowered for marker in skip_markers)


def append_param_group(param_groups, params, lr, name, args, weight_decay=None, **extra):
    if not params:
        return
    group = {"params": params, "lr": lr, "name": name, **extra}
    if weight_decay is not None:
        group["weight_decay"] = weight_decay
    param_groups.append(group)


def append_weight_decay_groups(param_groups, named_params, lr, name, args, **extra):
    if not named_params:
        return
    if not args.no_weight_decay_on_norm_bias:
        append_param_group(
            param_groups,
            [p for _, p in named_params],
            lr,
            name,
            args,
            **extra,
        )
        return

    decay_params = []
    no_decay_params = []
    for param_name, param in named_params:
        if should_skip_weight_decay(param_name, param):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    append_param_group(
        param_groups,
        decay_params,
        lr,
        name,
        args,
        weight_decay=args.weight_decay,
        **extra,
    )
    append_param_group(
        param_groups,
        no_decay_params,
        lr,
        f"{name}_no_decay",
        args,
        weight_decay=0.0,
        **extra,
    )


def build_optimizer(model, args):
    calibration_names = {"depth_scale", "depth_bias", "module.depth_scale", "module.depth_bias"}
    encoder_named_params = [
        (n, p)
        for n, p in model.named_parameters()
        if strip_encoder_prefix(n) is not None and p.requires_grad
    ]
    encoder_params = [p for _, p in encoder_named_params]
    encoder_patch_named_params = [
        (n, p) for n, p in encoder_named_params if is_encoder_patch_parameter(n)
    ]
    use_patch_lr_multiplier = abs(float(args.encoder_patch_lr_multiplier) - 1.0) > 1e-12
    encoder_main_named_params = (
        [(n, p) for n, p in encoder_named_params if not is_encoder_patch_parameter(n)]
        if use_patch_lr_multiplier
        else encoder_named_params
    )
    calibration_params = [
        p
        for n, p in model.named_parameters()
        if n in calibration_names and p.requires_grad
    ]
    decoder_named_params = [
        (n, p)
        for n, p in model.named_parameters()
        if strip_encoder_prefix(n) is None
        and n not in calibration_names
        and p.requires_grad
    ]
    decoder_params = [p for _, p in decoder_named_params]
    param_groups = []
    if encoder_params:
        if args.encoder_layer_lr_decay < 1.0:
            num_blocks = infer_encoder_num_blocks(model)
            if num_blocks <= 0:
                append_weight_decay_groups(
                    param_groups,
                    encoder_main_named_params,
                    args.encoder_lr,
                    "encoder",
                    args,
                )
            else:
                layer_groups = {}
                for name, param in encoder_main_named_params:
                    layer_id = encoder_layer_id(name, num_blocks)
                    lr_scale = float(args.encoder_layer_lr_decay) ** (num_blocks - layer_id)
                    group_name = f"encoder_l{layer_id:02d}"
                    if group_name not in layer_groups:
                        layer_groups[group_name] = {
                            "named_params": [],
                            "lr": args.encoder_lr * lr_scale,
                            "name": group_name,
                            "lr_scale": lr_scale,
                        }
                    layer_groups[group_name]["named_params"].append((name, param))
                for group_name in sorted(layer_groups):
                    group = layer_groups[group_name]
                    append_weight_decay_groups(
                        param_groups,
                        group["named_params"],
                        group["lr"],
                        group["name"],
                        args,
                        lr_scale=group["lr_scale"],
                    )
        else:
            append_weight_decay_groups(
                param_groups,
                encoder_main_named_params,
                args.encoder_lr,
                "encoder",
                args,
            )
        if use_patch_lr_multiplier:
            patch_lr_scale = (
                float(args.encoder_layer_lr_decay) ** infer_encoder_num_blocks(model)
                if args.encoder_layer_lr_decay < 1.0
                else 1.0
            )
            append_weight_decay_groups(
                param_groups,
                encoder_patch_named_params,
                args.encoder_lr * patch_lr_scale * args.encoder_patch_lr_multiplier,
                "encoder_patch",
                args,
                lr_scale=patch_lr_scale * args.encoder_patch_lr_multiplier,
            )
    append_weight_decay_groups(
        param_groups,
        decoder_named_params,
        args.decoder_lr,
        "decoder",
        args,
    )
    if calibration_params:
        calibration_lr = args.decoder_lr if args.calibration_lr is None else args.calibration_lr
        append_param_group(
            param_groups,
            calibration_params,
            calibration_lr,
            "calibration",
            args,
            weight_decay=0.0 if args.no_weight_decay_on_norm_bias else None,
        )
    if not param_groups:
        raise RuntimeError("No trainable parameters remain after applying protocol/freeze settings")
    LOGGER.info(
        "[optim] trainable encoder_params=%d decoder_params=%d calibration_params=%d groups=%s",
        sum(p.numel() for p in encoder_params),
        sum(p.numel() for p in decoder_params),
        sum(p.numel() for p in calibration_params),
        [group["name"] for group in param_groups],
    )
    if args.encoder_layer_lr_decay < 1.0:
        LOGGER.info(
            "[optim] encoder_layer_lr_decay=%.4f lr_range=[%.3e, %.3e]",
            args.encoder_layer_lr_decay,
            min(group["lr"] for group in param_groups if str(group.get("name", "")).startswith("encoder")),
            max(group["lr"] for group in param_groups if str(group.get("name", "")).startswith("encoder")),
        )
    if use_patch_lr_multiplier:
        LOGGER.info(
            "[optim] encoder_patch_lr_multiplier=%.4f patch_params=%d patch_lr=%.3e",
            args.encoder_patch_lr_multiplier,
            sum(param.numel() for _, param in encoder_patch_named_params),
            max(
                group["lr"]
                for group in param_groups
                if str(group.get("name", "")).startswith("encoder_patch")
            ),
        )
    if args.no_weight_decay_on_norm_bias:
        LOGGER.info(
            "[optim] no_weight_decay_on_norm_bias enabled decay_groups=%d no_decay_groups=%d",
            sum(1 for group in param_groups if group.get("weight_decay", args.weight_decay) != 0.0),
            sum(1 for group in param_groups if group.get("weight_decay", args.weight_decay) == 0.0),
        )
    return AdamW(param_groups, betas=(0.9, 0.999), weight_decay=args.weight_decay)


def get_group_lr(optimizer, name):
    for group in optimizer.param_groups:
        if group.get("name") == name:
            return group["lr"]
    prefix = f"{name}_"
    matching = [group["lr"] for group in optimizer.param_groups if str(group.get("name", "")).startswith(prefix)]
    if matching:
        return max(matching)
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
    if args.sample_wise_aux_loss:
        rmse_values = []
        l1_values = []
        batch_size = pred.shape[0]
        for sample_idx in range(batch_size):
            sample_mask = mask[sample_idx]
            if sample_mask.sum() == 0:
                continue
            sample_diff = pred[sample_idx][sample_mask] - depth[sample_idx][sample_mask]
            if args.rmse_loss_weight > 0:
                rmse_values.append(torch.sqrt(torch.mean(sample_diff.square()) + 1e-6))
            if args.l1_loss_weight > 0:
                l1_values.append(torch.mean(sample_diff.abs()))
        if args.rmse_loss_weight > 0 and rmse_values:
            rmse_aux = torch.stack(rmse_values).mean() / normalizer
            loss = loss + float(args.rmse_loss_weight) * rmse_aux
            loss_parts["rmse_aux"] = float(rmse_aux.detach().item())
        if args.l1_loss_weight > 0 and l1_values:
            l1_aux = torch.stack(l1_values).mean() / normalizer
            loss = loss + float(args.l1_loss_weight) * l1_aux
            loss_parts["l1_aux"] = float(l1_aux.detach().item())
    else:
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


def main():
    args = parse_args()
    init_distributed_if_needed(args)
    save_path = Path(args.save_path).expanduser()
    setup_logging(save_path, rank=args.rank)
    if args.auto_resume and args.resume is None:
        latest_checkpoint = save_path / "latest.pth"
        if latest_checkpoint.is_file():
            args.resume = str(latest_checkpoint)
    if args.grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {args.grad_accum_steps}")
    if args.encoder_patch_lr_multiplier <= 0:
        raise ValueError(
            "encoder_patch_lr_multiplier must be > 0, "
            f"got {args.encoder_patch_lr_multiplier}"
        )
    if not 0.0 <= args.random_horizontal_flip_prob <= 1.0:
        raise ValueError(
            "random_horizontal_flip_prob must be in [0, 1], "
            f"got {args.random_horizontal_flip_prob}"
        )
    if not 0.0 <= args.model_ema_decay < 1.0:
        raise ValueError(f"model_ema_decay must be in [0, 1), got {args.model_ema_decay}")
    if args.model_ema_start_step < 0:
        raise ValueError(f"model_ema_start_step must be >= 0, got {args.model_ema_start_step}")

    seed_everything(args.seed + int(getattr(args, "rank", 0)))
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
    trainset, testset, trainloader, testloader, protocol_info = build_loaders(args)
    quickloader = build_quickloader(testset, args)
    LOGGER.info("[data_protocol] %s", json.dumps(protocol_info, sort_keys=True))
    LOGGER.info("[data] train_samples=%d test_samples=%d train_iters=%d", len(trainset), len(testset), len(trainloader))

    model = build_dav2_depther(
        arch=args.arch,
        max_depth=args.max_depth if args.model_max_depth is None else args.model_max_depth,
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
    freeze_encoder_blocks_if_requested(model, args)
    freeze_base_model_if_requested(model, args)
    model = model.to(device)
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

    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.scheduler_gamma)
    criterion = SiLogLoss().to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda" and args.amp_dtype == "fp16")
    ema_model = build_ema_model(model, args, device)

    start_epoch = 0
    best = {"rmse": float("inf"), "epoch": -1}
    best_ema = {"rmse": float("inf"), "epoch": -1}
    global_optimizer_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        required = {"model", "optimizer", "scheduler", "epoch", "best", "global_optimizer_step"}
        if ema_model is not None:
            required.update({"ema_model", "best_ema"})
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            missing = sorted(required - set(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
            raise RuntimeError(f"DSEC depth resume checkpoint is incomplete; missing fields: {missing}")
        load_model_state_compat(unwrap_model(model), checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best = checkpoint["best"]
        global_optimizer_step = int(checkpoint["global_optimizer_step"])
        if ema_model is not None:
            best_ema = checkpoint["best_ema"]
            load_model_state_compat(ema_model, checkpoint["ema_model"])
        LOGGER.info("[resume] %s start_epoch=%d best=%s", args.resume, start_epoch, best)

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
    bad_quick_validations = 0
    should_stop = False
    if args.early_stop_patience > 0 and no_improve_validations >= args.early_stop_patience:
        LOGGER.info(
            "[early_stop] no RMSE improvement for %d validation(s); best=%s",
            no_improve_validations,
            best,
        )
        LOGGER.info("[done] best=%s", best)
        return

    for epoch in range(start_epoch, args.epochs):
        if getattr(args, "distributed", False) and isinstance(trainloader.sampler, DistributedSampler):
            trainloader.sampler.set_epoch(epoch)
        model.train()
        set_frozen_encoder_eval(model, args)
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
            loss, loss_parts = compute_depth_loss(pred, depth, mask, criterion, args)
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
                if ema_model is not None:
                    if global_optimizer_step == args.model_ema_start_step:
                        reset_ema_model(ema_model, model)
                    if global_optimizer_step >= args.model_ema_start_step:
                        update_ema_model(ema_model, model, args.model_ema_decay)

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
                    get_group_lr(optimizer, "encoder"),
                    get_group_lr(optimizer, "decoder"),
                )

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
                    if ema_model is not None and global_optimizer_step >= args.model_ema_start_step:
                        ema_metrics, ema_nsamples = evaluate(
                            ema_model,
                            eval_loader,
                            device,
                            args,
                            max_samples=max_samples,
                        )
                        LOGGER.info(
                            "[QuickTestEMA: %d/%d] [Iter: %d/%d] nsamples=%d train_loss=%.4f metrics=%s",
                            epoch + 1,
                            args.epochs,
                            i + 1,
                            len(trainloader),
                            ema_nsamples,
                            train_loss_so_far,
                            json.dumps(ema_metrics, sort_keys=True),
                        )
                    else:
                        ema_metrics = None
                else:
                    metrics = None
                    ema_metrics = None
                model.train()
                set_frozen_encoder_eval(model, args)

                if is_main_process(args):
                    if args.quick_stop_rmse > 0 and args.quick_stop_patience > 0:
                        if metrics["rmse"] > args.quick_stop_rmse:
                            bad_quick_validations += 1
                        else:
                            bad_quick_validations = 0
                        if bad_quick_validations >= args.quick_stop_patience:
                            LOGGER.info(
                                "[quick_stop] quick RMSE stayed above %.6f for %d validation(s); last=%.6f best=%s",
                                args.quick_stop_rmse,
                                bad_quick_validations,
                                metrics["rmse"],
                                best,
                            )
                            should_stop = True

                    should_run_full = (
                        args.quick_eval_full_trigger_rmse > 0
                        and metrics["rmse"] < args.quick_eval_full_trigger_rmse
                    )
                    should_run_full_ema = (
                        ema_metrics is not None
                        and args.quick_eval_full_trigger_rmse > 0
                        and ema_metrics["rmse"] < args.quick_eval_full_trigger_rmse
                    )
                    if should_run_full:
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
                            ema_model=ema_model,
                            best_ema=best_ema,
                            global_optimizer_step=global_optimizer_step,
                        )
                        model.train()
                        set_frozen_encoder_eval(model, args)
                    if should_run_full_ema and ema_model is not None:
                        best_ema, ema_improved, _, _ = log_full_validation(
                            ema_model,
                            testloader,
                            device,
                            args,
                            save_path,
                            optimizer,
                            scheduler,
                            epoch,
                            best_ema,
                            train_loss_so_far,
                            tag_extra=f"[Iter: {i + 1}/{len(trainloader)}] reason=quick_trigger",
                            tag_name="TestEMA",
                            checkpoint_name="best_ema.pth",
                            model_only_name="best_ema_model_only.pth",
                        )
                        no_improve_validations = 0 if ema_improved else no_improve_validations + 1
                        save_checkpoint(
                            save_path / "latest.pth",
                            model,
                            optimizer,
                            scheduler,
                            epoch,
                            best,
                            args,
                            ema_model=ema_model,
                            best_ema=best_ema,
                            global_optimizer_step=global_optimizer_step,
                        )
                        model.train()
                        set_frozen_encoder_eval(model, args)
                control = {
                    "bad_quick_validations": bad_quick_validations,
                    "should_stop": should_stop,
                    "best": best,
                    "best_ema": best_ema,
                    "no_improve_validations": no_improve_validations,
                }
                control = broadcast_object(control, args)
                bad_quick_validations = control["bad_quick_validations"]
                should_stop = control["should_stop"]
                best = control["best"]
                best_ema = control["best_ema"]
                no_improve_validations = control["no_improve_validations"]
                if should_stop:
                    break

            if args.max_train_iters_per_epoch > 0 and (i + 1) >= args.max_train_iters_per_epoch:
                LOGGER.info(
                    "[max_train_iters] stopping epoch %d after %d/%d iterations for debug validation",
                    epoch + 1,
                    i + 1,
                    len(trainloader),
                )
                break

        if should_stop:
            if is_main_process(args):
                save_checkpoint(
                    save_path / "latest.pth",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best,
                    args,
                    ema_model=ema_model,
                    best_ema=best_ema,
                    global_optimizer_step=global_optimizer_step,
                )
            break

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
                if ema_model is not None and global_optimizer_step >= args.model_ema_start_step:
                    best_ema, ema_improved, _, _ = log_full_validation(
                        ema_model,
                        testloader,
                        device,
                        args,
                        save_path,
                        optimizer,
                        scheduler,
                        epoch,
                        best_ema,
                        total_loss / max(1, len(trainloader)),
                        tag_name="TestEMA",
                        checkpoint_name="best_ema.pth",
                        model_only_name="best_ema_model_only.pth",
                    )
                    if ema_improved:
                        no_improve_validations = 0
            control = broadcast_object(
                {"best": best, "best_ema": best_ema, "no_improve_validations": no_improve_validations},
                args,
            )
            best = control["best"]
            best_ema = control["best_ema"]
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
                ema_model=ema_model,
                best_ema=best_ema,
                global_optimizer_step=global_optimizer_step,
            )

        if args.early_stop_patience > 0 and no_improve_validations >= args.early_stop_patience:
            LOGGER.info(
                "[early_stop] no RMSE improvement for %d validation(s); best=%s",
                no_improve_validations,
                best,
            )
            break

    LOGGER.info("[done] best=%s best_ema=%s", best, best_ema)
    if getattr(args, "distributed", False) and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
