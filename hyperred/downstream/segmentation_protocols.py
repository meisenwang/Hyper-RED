# Global batch sizes are measured before gradient accumulation.
TRAINING_DEFAULTS = {
    "ddd17": dict(
        world_size=1, epoch_num=120, encoder_lr=2e-6, decoder_lr=5e-6, weight_decay=1e-4,
        batch_size=32, grad_accum_steps=1, val_batch_size=1, seed=None,
        auto_resume=False, save_epoch_models=True,
        early_stop_patience=None, shuffle_each_epoch=False, optimizer_restart_epochs=(),
        loader_restart_epoch=0, val_batch_size_after_restart=None,
    ),
    "dsec": dict(
        world_size=1, epoch_num=240, encoder_lr=4e-6, decoder_lr=1.2e-5, weight_decay=5e-5,
        scheduler_gamma=0.97, scheduler_epoch=10, seed=None,
    ),
}

ARCH_OVERRIDES = {
    ("ddd17", "vitb16"): dict(world_size=2, auto_resume=True, optimizer_restart_epochs=(7, 65)),
    ("ddd17", "vitl16"): dict(
        world_size=4, epoch_num=80, batch_size=12, grad_accum_steps=3, val_batch_size=1,
        loader_restart_epoch=8, val_batch_size_after_restart=3, shuffle_each_epoch=True,
        seed=45, early_stop_patience=20,
        auto_resume=True, save_epoch_models=False,
    ),
    ("dsec", "vitl16"): dict(
        world_size=2, epoch_num=180, encoder_lr=5e-6, decoder_lr=2e-5,
        scheduler_gamma=0.98, scheduler_epoch=12,
    ),
}

HEAD_PARAM_PATTERNS = ("transfer.", "q.", "class_head.", "mask_head.", "upscale.")
EMBED_PARAM_PATTERNS = ("patch_embed",)


def segmentation_defaults(dataset_name, arch):
    dataset_name = str(dataset_name).strip().lower()
    if dataset_name not in TRAINING_DEFAULTS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    if arch not in ("vits16", "vitb16", "vitl16"):
        raise ValueError(f"Unsupported arch: {arch}")
    defaults = {**TRAINING_DEFAULTS[dataset_name], **ARCH_OVERRIDES.get((dataset_name, arch), {})}
    defaults["experiment_id"] = f"{dataset_name}-{arch}-full"
    return defaults


def fill_segmentation_args(args, dataset_name):
    for key, value in segmentation_defaults(dataset_name, args.arch).items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


def configure_trainable_parameters(model, backbone_depth):
    for param in model.parameters():
        param.requires_grad = False

    train_names = {
        "embed": [],
        "backbone": [],
        "head": [],
    }
    backbone_patterns = tuple(f"blocks.{index}." for index in range(int(backbone_depth)))

    for name, param in model.named_parameters():
        if any(pattern in name for pattern in HEAD_PARAM_PATTERNS):
            param.requires_grad = True
            train_names["head"].append(name)
        elif any(pattern in name for pattern in EMBED_PARAM_PATTERNS):
            param.requires_grad = True
            train_names["embed"].append(name)
        elif any(pattern in name for pattern in backbone_patterns):
            param.requires_grad = True
            train_names["backbone"].append(name)

    return train_names


def make_parameter_groups(model, train_names, encoder_lr, decoder_lr):
    named_params = dict(model.named_parameters())
    specs = [
        ("embed", encoder_lr),
        ("backbone", encoder_lr),
        ("head", decoder_lr),
    ]
    param_groups = []
    for group_name, lr in specs:
        names = train_names[group_name]
        params = [named_params[name] for name in names if named_params[name].requires_grad]
        if params:
            param_groups.append({"params": params, "lr": lr, "group_name": group_name})

    if not param_groups:
        raise RuntimeError("No trainable parameters were selected for segmentation fine-tuning")
    return param_groups
