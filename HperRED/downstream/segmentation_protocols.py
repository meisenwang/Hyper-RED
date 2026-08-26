from dataclasses import dataclass

FULL_PROTOCOL_DEFAULTS = {
    "ddd17": {
        "epochs": 20,
        "encoder_lr": 2e-6,
        "decoder_lr": 5e-6,
        "weight_decay": 1e-4,
    },
    "dsec": {
        "epochs": 30,
        "encoder_lr": 2e-6,
        "decoder_lr": 4e-6,
        "weight_decay": 1e-4,
    },
}

LINEAR_PROBE_DEFAULTS = {
    "epochs": 20,
    "decoder_lr": 5e-4,
    "weight_decay": 1e-4,
}

HEAD_PARAM_PATTERNS = ("transfer.", "q.", "class_head.", "mask_head.", "upscale.")
EMBED_PARAM_PATTERNS = ("patch_embed",)


@dataclass(frozen=True)
class SegmentationProtocol:
    name: str
    epoch_num: int
    encoder_lr: float
    decoder_lr: float
    weight_decay: float
    freeze_encoder: bool

    @property
    def tag(self):
        return self.name


def normalize_protocol(protocol):
    protocol = str(protocol).strip().lower().replace("_", "-")
    aliases = {
        "linear": "lp",
        "linear-probe": "lp",
        "linear-probing": "lp",
        "100": "full",
        "100p": "full",
        "100%": "full",
    }
    protocol = aliases.get(protocol, protocol)

    if protocol not in {"full", "lp"}:
        raise ValueError(
            f"Unsupported segmentation protocol: {protocol}. "
            "Use full or lp."
        )
    return protocol


def resolve_segmentation_protocol(
    dataset_name,
    protocol="full",
    epoch_num=None,
    encoder_lr=None,
    decoder_lr=None,
    weight_decay=None,
):
    dataset_name = str(dataset_name).strip().lower()
    if dataset_name not in FULL_PROTOCOL_DEFAULTS:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    protocol = normalize_protocol(protocol)
    full_defaults = FULL_PROTOCOL_DEFAULTS[dataset_name]

    if protocol == "lp":
        default_epochs = LINEAR_PROBE_DEFAULTS["epochs"]
        default_encoder_lr = 0.0
        default_decoder_lr = LINEAR_PROBE_DEFAULTS["decoder_lr"]
        default_weight_decay = LINEAR_PROBE_DEFAULTS["weight_decay"]
        freeze_encoder = True
    else:
        default_epochs = full_defaults["epochs"]
        default_encoder_lr = full_defaults["encoder_lr"]
        default_decoder_lr = full_defaults["decoder_lr"]
        default_weight_decay = full_defaults["weight_decay"]
        freeze_encoder = False

    return SegmentationProtocol(
        name=protocol,
        epoch_num=int(default_epochs if epoch_num is None else epoch_num),
        encoder_lr=float(default_encoder_lr if encoder_lr is None else encoder_lr),
        decoder_lr=float(default_decoder_lr if decoder_lr is None else decoder_lr),
        weight_decay=float(default_weight_decay if weight_decay is None else weight_decay),
        freeze_encoder=freeze_encoder,
    )


def configure_trainable_parameters(model, backbone_depth, protocol):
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
        elif not protocol.freeze_encoder and any(pattern in name for pattern in EMBED_PARAM_PATTERNS):
            param.requires_grad = True
            train_names["embed"].append(name)
        elif not protocol.freeze_encoder and any(pattern in name for pattern in backbone_patterns):
            param.requires_grad = True
            train_names["backbone"].append(name)

    return train_names


def make_parameter_groups(model, train_names, protocol):
    named_params = dict(model.named_parameters())
    specs = [
        ("embed", protocol.encoder_lr),
        ("backbone", protocol.encoder_lr),
        ("head", protocol.decoder_lr),
    ]
    param_groups = []
    for group_name, lr in specs:
        names = train_names.get(group_name, [])
        params = [named_params[name] for name in names if named_params[name].requires_grad]
        if params:
            param_groups.append({"params": params, "lr": lr, "group_name": group_name})

    if not param_groups:
        raise RuntimeError("No trainable parameters were selected for the downstream protocol")
    return param_groups
