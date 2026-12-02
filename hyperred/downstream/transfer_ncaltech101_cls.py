#!/usr/bin/env python
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dinov3.hub.backbones import dinov3_vitb16, dinov3_vitl16, dinov3_vits16
from HperRED.paths import DEFAULT_EVENT_WEIGHTS, DOWNSTREAM_DATA_ROOT, OUTPUT_ROOT, VFM_BEST_ROOT, default_checkpoint, resolve_path


NCALTECH101_MEAN = [
    0.07345665057179958,
    0.044384568266469575,
    0.07111679748300691,
]
NCALTECH101_STD = [
    0.1123363415472064,
    0.0871208312838255,
    0.1125534886378027,
]

DEFAULT_DATA_ROOT = DOWNSTREAM_DATA_ROOT / "n-caltech101-cls"
DEFAULT_OUTPUT_ROOT = OUTPUT_ROOT / "cls/n-caltech101"


def set_seed(seed):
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


def load_torch_checkpoint(path):
    path = resolve_path(path)
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def default_event_weight(arch):
    try:
        return DEFAULT_EVENT_WEIGHTS[arch]
    except KeyError as exc:
        raise ValueError(f"Unsupported architecture: {arch}") from exc


def split_names(value):
    if isinstance(value, str):
        values = value.replace("+", ",").split(",")
    else:
        values = value
    names = ["val" if item == "valid" else str(item) for item in values if str(item)]
    if not names:
        raise ValueError("At least one dataset split is required")
    return names


class NCaltech101Dataset(Dataset):
    """Finite directory dataset used by the released N-Caltech101 runs."""

    def __init__(
        self,
        root_dir,
        split,
        transform=None,
        class_names=None,
        exclude_classes=None,
    ):
        self.root_dir = Path(root_dir).expanduser()
        self.splits = split_names(split)
        self.transform = transform
        excluded = set(exclude_classes or [])

        for split_name in self.splits:
            split_root = self.root_dir / split_name
            if not split_root.is_dir():
                raise FileNotFoundError(f"N-Caltech101 split directory not found: {split_root}")

        if class_names is None:
            first_root = self.root_dir / self.splits[0]
            class_names = [
                path.name
                for path in sorted(first_root.iterdir())
                if path.is_dir() and path.name not in excluded
            ]
        self.class_names = [name for name in class_names if name not in excluded]
        self.class_to_idx = {name: index for index, name in enumerate(self.class_names)}
        self.samples = []

        for split_name in self.splits:
            split_root = self.root_dir / split_name
            for class_name in self.class_names:
                class_root = split_root / class_name
                if not class_root.is_dir():
                    raise FileNotFoundError(
                        f"N-Caltech101 class directory missing from split {split_name}: {class_root}"
                    )
                for pattern in ("*.JPEG", "*.jpg", "*.jpeg", "*.png"):
                    self.samples.extend(
                        (path, self.class_to_idx[class_name])
                        for path in sorted(class_root.glob(pattern))
                    )

        if not self.class_names:
            raise RuntimeError(f"No N-Caltech101 classes found under {self.root_dir}")
        if not self.samples:
            raise RuntimeError(
                f"No N-Caltech101 images found under {self.root_dir}; splits={self.splits}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def make_val_transform(args, mean, std):
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize(
                (args.input_size, args.input_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.Normalize(mean, std),
        ]
    )


def build_datasets(args, train_transform, eval_transform):
    train_dataset = NCaltech101Dataset(
        args.data_root,
        args.train_splits,
        train_transform,
        exclude_classes=args.exclude_classes,
    )
    eval_dataset = NCaltech101Dataset(
        args.data_root,
        args.eval_split,
        eval_transform,
        class_names=train_dataset.class_names,
        exclude_classes=args.exclude_classes,
    )
    if train_dataset.class_names != eval_dataset.class_names:
        raise RuntimeError("N-Caltech101 train/evaluation class order differs")
    return train_dataset, eval_dataset


def strip_event_encoder_prefix(checkpoint):
    state = checkpoint
    if isinstance(state, dict) and "event_encoder" in state:
        state = state["event_encoder"]
    if not isinstance(state, dict):
        raise ValueError("Event encoder checkpoint must contain a state dictionary")
    if not state:
        raise ValueError("Event encoder checkpoint state dictionary is empty")
    if not all(isinstance(key, str) for key in state):
        raise ValueError("Event encoder checkpoint keys must be strings")

    for prefix in ("module.event_encoder.", "event_encoder."):
        if all(key.startswith(prefix) for key in state):
            return {key[len(prefix) :]: value for key, value in state.items()}

    example = next(iter(state))
    raise ValueError(
        "Event encoder checkpoint must use either 'module.event_encoder.*' or "
        f"'event_encoder.*' keys; found '{example}'"
    )


def build_encoder(arch):
    if arch == "vits16":
        return dinov3_vits16(), 384, 256
    if arch == "vitb16":
        return dinov3_vitb16(), 768, 256
    if arch == "vitl16":
        return dinov3_vitl16(), 1024, 256
    raise ValueError(f"Unsupported architecture: {arch}")


class EventClassifier(nn.Module):
    """Released N-Caltech101 classifier: DINOv3 event encoder + CLS MLP head."""

    def __init__(
        self,
        arch,
        num_classes,
        event_weight,
        pooling="cls",
        head_dropout=0.0,
        head_type="mlp",
        head_hidden_ratio=1.0,
    ):
        super().__init__()
        if pooling != "cls":
            raise ValueError("The released N-Caltech101 protocol requires pooling='cls'")
        if head_type != "mlp":
            raise ValueError("The released N-Caltech101 protocol requires head_type='mlp'")

        self.arch = arch
        self.pooling = pooling
        self.head_type = head_type
        self.encoder, embed_dim, self.input_size = build_encoder(arch)

        checkpoint = load_torch_checkpoint(event_weight)
        self.weight_source = (
            "event_encoder_wrapper"
            if isinstance(checkpoint, dict) and "event_encoder" in checkpoint
            else "standalone_event_encoder"
        )
        state = strip_event_encoder_prefix(checkpoint)
        self.encoder.load_state_dict(state, strict=True)

        hidden_dim = max(num_classes, int(round(embed_dim * float(head_hidden_ratio))))
        self.head_dropout = nn.Dropout(p=float(head_dropout))
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=float(head_dropout)),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, images):
        features = self.encoder.forward_features(images)
        cls_token = self.head_dropout(features["x_norm_clstoken"])
        return self.head(cls_token)


def checkpoint_model_config(checkpoint):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("args"), dict):
        raise ValueError("N-Caltech101 checkpoint must contain an 'args' metadata dictionary")
    checkpoint_args = checkpoint["args"]
    required = ("arch", "pooling", "head_type", "head_hidden_ratio", "head_dropout")
    missing = [key for key in required if key not in checkpoint_args]
    if missing:
        raise ValueError(f"N-Caltech101 checkpoint metadata is missing: {', '.join(missing)}")

    arch = checkpoint_args["arch"]
    pooling = checkpoint_args["pooling"]
    head_type = checkpoint_args["head_type"]
    head_hidden_ratio = checkpoint_args["head_hidden_ratio"]
    head_dropout = checkpoint_args["head_dropout"]
    if arch not in DEFAULT_EVENT_WEIGHTS:
        raise ValueError(f"Unsupported architecture in N-Caltech101 checkpoint metadata: {arch}")
    if pooling != "cls" or head_type != "mlp":
        raise ValueError(
            "Checkpoint is not from the released N-Caltech101 CLS+MLP protocol: "
            f"pooling={pooling}, head_type={head_type}"
        )
    return {
        "arch": arch,
        "pooling": pooling,
        "head_type": head_type,
        "head_hidden_ratio": float(head_hidden_ratio),
        "head_dropout": float(head_dropout),
    }


def load_checkpoint_strict(model, checkpoint):
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("N-Caltech101 checkpoint must contain a 'model' state dictionary")
    state = checkpoint["model"]
    return model.load_state_dict(state, strict=True)


def accuracy(logits, targets, topk=(1, 5)):
    with torch.no_grad():
        max_k = min(max(topk), logits.shape[1])
        predictions = logits.topk(max_k, dim=1, largest=True, sorted=True).indices.t()
        correct = predictions.eq(targets.reshape(1, -1).expand_as(predictions))
        values = []
        for k in topk:
            count = correct[: min(k, max_k)].reshape(-1).float().sum()
            values.append((count * (100.0 / targets.numel())).item())
        return values


def log_line(log_file, message):
    print(message, flush=True)
    with Path(log_file).open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


@torch.no_grad()
def validate(model, loader, device, amp_dtype, max_batches=None, log_file=None, tag="Val", log_every=0):
    model.eval()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_count = 0
    started = time.time()

    for batch_index, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = images.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
        batch_size = targets.numel()
        top1, top5 = accuracy(logits, targets)
        total_loss += loss.item() * batch_size
        total_top1 += top1 * batch_size
        total_top5 += top5 * batch_size
        total_count += batch_size

        if log_file is not None and log_every and (batch_index + 1) % log_every == 0:
            log_line(
                log_file,
                f"[{tag}Progress] batch={batch_index + 1}/{len(loader)} "
                f"samples={total_count} acc1={total_top1 / max(1, total_count):.4f} "
                f"acc5={total_top5 / max(1, total_count):.4f} "
                f"elapsed={time.time() - started:.1f}s",
            )

    return {
        "loss": total_loss / max(1, total_count),
        "top1": total_top1 / max(1, total_count),
        "top5": total_top5 / max(1, total_count),
    }


def parameter_groups(model, weight_decay, encoder_lr, head_lr):
    encoder_parameters = []
    head_decay = []
    head_no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encoder."):
            encoder_parameters.append(parameter)
        elif parameter.ndim < 2 or name.endswith(".bias"):
            head_no_decay.append(parameter)
        else:
            head_decay.append(parameter)
    return [
        {
            "params": encoder_parameters,
            "weight_decay": weight_decay,
            "lr": encoder_lr,
            "base_lr": encoder_lr,
            "group_type": "encoder",
        },
        {
            "params": head_decay,
            "weight_decay": weight_decay,
            "lr": head_lr,
            "base_lr": head_lr,
            "group_type": "head",
        },
        {
            "params": head_no_decay,
            "weight_decay": 0.0,
            "lr": head_lr,
            "base_lr": head_lr,
            "group_type": "head",
        },
    ]


def group_learning_rate(optimizer, group_type):
    values = [
        group["lr"]
        for group in optimizer.param_groups
        if group.get("group_type") == group_type
    ]
    return max(values) if values else 0.0


def checkpoint_args(args):
    values = vars(args).copy()
    values.update(
        {
            "dataset_name": "ncaltech101",
            "data_format": "directory",
            "pooling": "cls",
            "head_type": "mlp",
        }
    )
    return values


def save_checkpoint(
    checkpoint_dir,
    step,
    model,
    optimizer,
    scaler,
    best_top1,
    best_step,
    args,
    save_latest,
    save_best,
):
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "best_top1": best_top1,
        "best_step": best_step,
        "args": checkpoint_args(args),
    }
    if save_latest:
        torch.save(state, checkpoint_dir / "latest.pth")
    if save_best:
        torch.save(state, checkpoint_dir / "best.pth")


def make_loader(dataset, args, shuffle):
    generator_seed = args.seed if shuffle else args.seed + 1
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=build_generator(generator_seed),
    )


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    save_dir = Path(args.output_root).expanduser() / args.experiment_id
    checkpoint_dir = save_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_file = save_dir / "train.log"

    train_transform = make_val_transform(args, args.mean, args.std)
    eval_transform = make_val_transform(args, args.mean, args.std)
    train_dataset, eval_dataset = build_datasets(args, train_transform, eval_transform)
    if len(train_dataset.class_names) != 100:
        raise RuntimeError(
            "The released N-Caltech101 protocol expects exactly 100 classes after exclusions; "
            f"found {len(train_dataset.class_names)}"
        )

    event_weight = args.event_weight or str(default_event_weight(args.arch))
    model = EventClassifier(
        arch=args.arch,
        num_classes=len(train_dataset.class_names),
        event_weight=event_weight,
        head_dropout=args.head_dropout,
        head_hidden_ratio=args.head_hidden_ratio,
    ).to(device)
    if args.input_size != model.input_size:
        raise ValueError(
            f"The released protocol requires input_size={model.input_size}; got {args.input_size}"
        )

    train_loader = make_loader(train_dataset, args, shuffle=True)
    eval_loader = make_loader(eval_dataset, args, shuffle=False)
    grad_accum_steps = max(1, args.grad_accum_steps)
    micro_steps_per_epoch = len(train_loader)
    steps_per_epoch = math.ceil(micro_steps_per_epoch / grad_accum_steps)
    effective_steps = args.epochs * steps_per_epoch

    configured_groups = parameter_groups(
        model,
        weight_decay=args.weight_decay,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
    )
    optimizer = torch.optim.AdamW(configured_groups)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and args.amp_dtype == "fp16",
    )
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    start_step = 0
    best_top1 = -1.0
    best_step = -1
    latest_path = checkpoint_dir / "latest.pth"
    if args.auto_resume and latest_path.is_file():
        checkpoint = load_torch_checkpoint(latest_path)
        required = {"model", "optimizer", "scaler", "step", "best_top1", "best_step"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            missing = sorted(required - set(checkpoint)) if isinstance(checkpoint, dict) else sorted(required)
            raise RuntimeError(f"N-Caltech101 resume checkpoint is incomplete; missing fields: {missing}")
        load_checkpoint_strict(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group, configured in zip(optimizer.param_groups, configured_groups):
            group["base_lr"] = configured["base_lr"]
            group["weight_decay"] = configured["weight_decay"]
        scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint["step"]) + 1
        best_top1 = float(checkpoint["best_top1"])
        best_step = int(checkpoint["best_step"])
        log_line(
            log_file,
            f"[resume] latest.pth start_step={start_step} "
            f"best_top1={best_top1:.4f} best_step={best_step}",
        )

    config = checkpoint_args(args)
    config.update(
        {
            "event_weight": str(event_weight),
            "num_classes": len(train_dataset.class_names),
            "class_names": train_dataset.class_names,
            "train_size": len(train_dataset),
            "eval_size": len(eval_dataset),
            "micro_steps_per_epoch": micro_steps_per_epoch,
            "steps_per_epoch": steps_per_epoch,
            "effective_steps": effective_steps,
            "effective_batch_size": args.batch_size * grad_accum_steps,
            "train_augmentation": "disabled",
            "weight_source": model.weight_source,
        }
    )
    with (save_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    log_line(log_file, f"[config] experiment_id={args.experiment_id}")
    log_line(log_file, "[config] dataset_name=ncaltech101 data_format=directory")
    log_line(
        log_file,
        f"[config] train_splits={','.join(args.train_splits)} "
        f"eval_split={args.eval_split} exclude_classes={args.exclude_classes}",
    )
    log_line(log_file, f"[config] mean={args.mean} std={args.std}")
    log_line(
        log_file,
        f"[config] arch={args.arch} pooling=cls head_type=mlp "
        f"head_hidden_ratio={args.head_hidden_ratio} event_weight={event_weight}",
    )
    log_line(
        log_file,
        f"[config] train_size={len(train_dataset)} eval_size={len(eval_dataset)} "
        f"classes={len(train_dataset.class_names)} epochs={args.epochs} "
        f"steps_per_epoch={steps_per_epoch} effective_steps={effective_steps}",
    )
    log_line(
        log_file,
        f"[config] optimizer=AdamW encoder_lr={args.encoder_lr:.8g} "
        f"head_lr={args.head_lr:.8g} weight_decay={args.weight_decay} "
        f"scheduler=exponential gamma={args.scheduler_gamma} "
        f"scheduler_epoch={args.scheduler_epoch} amp_dtype={args.amp_dtype}",
    )

    if args.validate_on_start:
        metrics = validate(
            model,
            eval_loader,
            device,
            amp_dtype,
            max_batches=args.max_val_batches,
            log_file=log_file,
            tag="Val0",
            log_every=args.val_log_every,
        )
        if start_step == 0 or metrics["top1"] > best_top1:
            best_top1 = metrics["top1"]
            best_step = -1
        log_line(
            log_file,
            f"[Val: 0] loss={metrics['loss']:.4f} top1={metrics['top1']:.4f} "
            f"top5={metrics['top5']:.4f} best_top1={best_top1:.4f}",
        )

    train_iterator = iter(train_loader)
    model.train()
    running_loss = 0.0
    running_top1 = 0.0
    running_top5 = 0.0
    running_count = 0
    last_time = time.time()

    for step in range(start_step, effective_steps):
        epoch_index = step // steps_per_epoch
        lr_factor = args.scheduler_gamma ** (
            epoch_index // max(1, args.scheduler_epoch)
        )
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor

        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum_steps):
            try:
                images, targets = next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                images, targets = next(train_iterator)
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                loss = F.cross_entropy(
                    logits,
                    targets,
                    label_smoothing=args.label_smoothing,
                )
            scaler.scale(loss / grad_accum_steps).backward()
            batch_size = targets.numel()
            top1, top5 = accuracy(logits.detach(), targets)
            running_loss += loss.item() * batch_size
            running_top1 += top1 * batch_size
            running_top5 += top5 * batch_size
            running_count += batch_size

        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
        nn.utils.clip_grad_value_(model.parameters(), args.grad_clip_value)
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0:
            now = time.time()
            log_line(
                log_file,
                f"[Train: {step}] epoch={epoch_index + 1}/{args.epochs} "
                f"iter={step % steps_per_epoch}/{steps_per_epoch} "
                f"encoder_lr={group_learning_rate(optimizer, 'encoder'):.8g} "
                f"head_lr={group_learning_rate(optimizer, 'head'):.8g} "
                f"loss={running_loss / max(1, running_count):.4f} "
                f"top1={running_top1 / max(1, running_count):.4f} "
                f"top5={running_top5 / max(1, running_count):.4f} "
                f"grad_norm={float(grad_norm):.4f} dt={now - last_time:.2f}",
            )
            running_loss = 0.0
            running_top1 = 0.0
            running_top5 = 0.0
            running_count = 0
            last_time = now

        should_validate = (step + 1) % steps_per_epoch == 0 or (step + 1) == effective_steps
        if not should_validate:
            continue

        completed_epoch = math.ceil((step + 1) / steps_per_epoch)
        metrics = validate(
            model,
            eval_loader,
            device,
            amp_dtype,
            max_batches=args.max_val_batches,
            log_file=log_file,
            tag=f"ValE{completed_epoch}",
            log_every=args.val_log_every,
        )
        improved = metrics["top1"] > best_top1
        if improved:
            best_top1 = metrics["top1"]
            best_step = step
        save_latest = (
            (step + 1) == effective_steps
            or completed_epoch % max(1, args.latest_save_every) == 0
        )
        save_checkpoint(
            checkpoint_dir,
            step,
            model,
            optimizer,
            scaler,
            best_top1,
            best_step,
            args,
            save_latest=save_latest,
            save_best=improved,
        )
        log_line(
            log_file,
            f"[Val: {step + 1}] epoch={completed_epoch} "
            f"loss={metrics['loss']:.4f} top1={metrics['top1']:.4f} "
            f"top5={metrics['top5']:.4f} best_top1={best_top1:.4f} "
            f"best_step={best_step} saved_latest={save_latest} saved_best={improved}",
        )
        model.train()

    log_line(log_file, f"[done] best_top1={best_top1:.4f} best_step={best_step}")


def evaluate(args):
    if not args.eval_checkpoint:
        raise ValueError("--eval-checkpoint is required with --eval-only")
    set_seed(args.seed)
    device = torch.device(args.device)
    save_dir = Path(args.output_root).expanduser() / args.experiment_id
    save_dir.mkdir(parents=True, exist_ok=True)
    log_file = save_dir / "eval.log"

    transform = make_val_transform(args, args.mean, args.std)
    dataset = NCaltech101Dataset(
        args.data_root,
        args.eval_split,
        transform,
        exclude_classes=args.exclude_classes,
    )
    if len(dataset.class_names) != 100:
        raise RuntimeError(
            "The released N-Caltech101 protocol expects exactly 100 classes after exclusions; "
            f"found {len(dataset.class_names)}"
        )

    checkpoint_path = resolve_path(args.eval_checkpoint)
    checkpoint = load_torch_checkpoint(checkpoint_path)
    model_config = checkpoint_model_config(checkpoint)
    event_weight = args.event_weight or str(default_event_weight(model_config["arch"]))
    model = EventClassifier(
        arch=model_config["arch"],
        num_classes=len(dataset.class_names),
        event_weight=event_weight,
        pooling=model_config["pooling"],
        head_type=model_config["head_type"],
        head_hidden_ratio=model_config["head_hidden_ratio"],
        head_dropout=model_config["head_dropout"],
    ).to(device)
    load_checkpoint_strict(model, checkpoint)
    loader = make_loader(dataset, args, shuffle=False)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16

    log_line(
        log_file,
        f"[eval_config] dataset=ncaltech101 checkpoint={checkpoint_path} "
        f"arch={model_config['arch']} pooling=cls head_type=mlp "
        f"event_weight={event_weight} samples={len(dataset)} classes={len(dataset.class_names)}",
    )
    metrics = validate(
        model,
        loader,
        device,
        amp_dtype,
        max_batches=args.max_val_batches,
        log_file=log_file,
        tag="Eval",
        log_every=args.val_log_every,
    )
    log_line(
        log_file,
        f"[Eval] loss={metrics['loss']:.4f} top1={metrics['top1']:.4f} "
        f"top5={metrics['top5']:.4f}",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train or evaluate the released HperRED N-Caltech101 protocol."
    )
    parser.add_argument("--experiment-id")
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--train-splits", nargs="+", default=["train", "val"])
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--exclude-classes", nargs="*", default=["background_google"])
    parser.add_argument("--mean", nargs=3, type=float, default=NCALTECH101_MEAN)
    parser.add_argument("--std", nargs=3, type=float, default=NCALTECH101_STD)
    parser.add_argument("--event-weight")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--arch", choices=list(DEFAULT_EVENT_WEIGHTS), default="vitb16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--weight-decay", type=float, default=8.75e-5)
    parser.add_argument("--scheduler-gamma", type=float, default=0.95)
    parser.add_argument("--scheduler-epoch", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--latest-save-every", type=int, default=5)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--grad-clip-value", type=float, default=1e9)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--head-dropout", type=float, default=0.0)
    parser.add_argument("--head-hidden-ratio", type=float, default=1.0)
    parser.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--auto-resume", action=argparse.BooleanOptionalAction)
    parser.add_argument("--validate-on-start", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-checkpoint")
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--val-log-every", type=int)

    args = parser.parse_args(argv)
    arch_name = args.arch.removesuffix("16")
    is_small = args.arch == "vits16"
    defaults = {
        "experiment_id": f"ncaltech101_{arch_name}_full",
        "encoder_lr": 1.5e-5 if is_small else 2e-5,
        "head_lr": 2e-4 if is_small else 1.5e-4,
        "auto_resume": args.arch == "vitb16",
        "val_log_every": 100 if is_small and not args.eval_only else 10,
    }
    if args.eval_only:
        checkpoint_dir = VFM_BEST_ROOT / "cls/n-caltech101" / f"best_{arch_name}" / "checkpoints"
        run_name = args.experiment_id or defaults["experiment_id"]
        trained = Path(args.output_root).expanduser() / run_name / "checkpoints" / "best.pth"
        defaults["eval_checkpoint"] = str(default_checkpoint(checkpoint_dir / "best.pth", trained))
    else:
        defaults["event_weight"] = str(default_event_weight(args.arch))
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.eval_only:
        evaluate(arguments)
    else:
        train(arguments)
