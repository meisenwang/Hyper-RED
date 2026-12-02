# The segmentation heads and query injection use the EoMT model design
# (Copyright 2025 Mobile Perception Systems Lab at TU/e, see eomt/LICENSE).
# Source: https://github.com/tue-mps/eomt/blob/aa017c34afbe023de9462b17ae6067b52fef9867/models/eomt.py
# Hyper-RED connects these heads to the DINOv3 token and rotary-position APIs
# (Copyright Meta Platforms, Inc. and affiliates, see dinov3/LICENSE.md).
from pathlib import Path

import math
import torch
import torch.nn as nn

from dinov3.hub.backbones import dinov3_vitb16, dinov3_vitl16, dinov3_vits16
from eomt.models.scale_block import ScaleBlock
from HperRED.paths import PRETRAINED_ROOT


PRETRAINED_DIR = PRETRAINED_ROOT
DEFAULT_EOMT_WEIGHTS = {
    "vits16": PRETRAINED_DIR / "coco_panoptic_eomt_small_640_2x.bin",
    "vitb16": PRETRAINED_DIR / "coco_panoptic_eomt_base_640_2x.bin",
    "vitl16": PRETRAINED_DIR / "coco_panoptic_eomt_large_640.bin",
}
DEFAULT_EOMT_WEIGHT = DEFAULT_EOMT_WEIGHTS["vitl16"]


def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def to_per_pixel_logits_semantic(mask_logits, class_logits):
    return torch.einsum(
        "bqhw, bqc -> bchw",
        mask_logits.sigmoid(),
        class_logits.softmax(dim=-1)[..., :-1],
    )


def _strip_known_prefix(key):
    for prefix in (
        "module.network.",
        "network.",
        "module.model.",
        "model.",
        "module.",
    ):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def load_event_encoder_weight(model, weight_path, strict=True):
    """Load HperRED event-encoder weights into an EoMT encoder/backbone.

    Pretraining checkpoints use module.event_encoder.* keys. Downstream EoMT
    models use encoder.* before DDP and module.encoder.* after DDP. This helper
    requires an exact encoder key/shape match and leaves queries/decoder/head
    untouched.
    """
    weight_path = Path(weight_path).expanduser()
    if not weight_path.is_file():
        raise FileNotFoundError(f"Event encoder checkpoint not found: {weight_path}")

    checkpoint = torch.load(weight_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "event_encoder" in checkpoint:
        checkpoint = checkpoint["event_encoder"]
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError(f"Event encoder checkpoint must contain a non-empty state dictionary: {weight_path}")
    if not all(isinstance(key, str) for key in checkpoint):
        raise ValueError(f"Event encoder checkpoint keys must be strings: {weight_path}")

    source_prefix = None
    for prefix in ("module.event_encoder.", "event_encoder."):
        if all(key.startswith(prefix) for key in checkpoint):
            source_prefix = prefix
            break
    if source_prefix is None:
        example = next(iter(checkpoint))
        raise ValueError(
            "Event encoder checkpoint must use either 'module.event_encoder.*' or "
            f"'event_encoder.*' keys; found '{example}' in {weight_path}"
        )

    model_state = model.state_dict()
    target_prefix = None
    for prefix in ("encoder.", "module.encoder."):
        if any(key.startswith(prefix) for key in model_state):
            target_prefix = prefix
            break
    if target_prefix is None:
        raise RuntimeError(f"Target model has no encoder state keys for {weight_path}")

    mapped = {
        f"{target_prefix}{key[len(source_prefix):]}": value
        for key, value in checkpoint.items()
    }
    expected = {
        key: value
        for key, value in model_state.items()
        if key.startswith(target_prefix)
    }
    missing = sorted(set(expected) - set(mapped))
    unexpected = sorted(set(mapped) - set(expected))
    shape_mismatches = [
        key
        for key in sorted(set(expected) & set(mapped))
        if expected[key].shape != mapped[key].shape
    ]
    if missing or unexpected or shape_mismatches:
        details = []
        if missing:
            details.append(f"missing={missing[:5]}")
        if unexpected:
            details.append(f"unexpected={unexpected[:5]}")
        if shape_mismatches:
            details.append(f"shape_mismatch={shape_mismatches[:5]}")
        raise RuntimeError(
            "Event encoder checkpoint does not exactly match the target encoder "
            f"in {weight_path} ({'; '.join(details)})"
        )

    model_state.update(mapped)
    model.load_state_dict(model_state, strict=strict)
    return len(mapped), []


class _EoMTBase(nn.Module):
    def _load_backbone(self):
        if not Path(self.backbone_weight).is_file():
            raise FileNotFoundError(f"DINOv3 backbone checkpoint not found: {self.backbone_weight}")
        checkpoint = torch.load(self.backbone_weight, map_location="cpu")
        self.encoder.load_state_dict(checkpoint, strict=True)

    def _load_eomt_decoder(self):
        if not Path(self.eomt_weight).is_file():
            raise FileNotFoundError(
                f"EoMT decoder checkpoint not found: {self.eomt_weight}. "
                "Download a released EoMT semantic-segmentation checkpoint and pass it as eomt_weight."
            )
        checkpoint = torch.load(self.eomt_weight, map_location="cpu", weights_only=True)
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if "train_model" in checkpoint:
            checkpoint = checkpoint["train_model"]

        q_state_dict = self.q.state_dict()
        mask_head_state_dict = self.mask_head.state_dict()
        upscale_state_dict = self.upscale.state_dict()
        loaded = {"q": set(), "mask_head": set(), "upscale": set()}

        for key, value in checkpoint.items():
            key = _strip_known_prefix(key)
            if key == "queries.weight":
                key = "q.weight"

            if key.startswith("q."):
                dst_key = key.replace("q.", "", 1)
                if (
                    dst_key in q_state_dict
                    and dst_key == "weight"
                    and value.ndim == 2
                    and q_state_dict[dst_key].shape[1] == value.shape[1]
                    and value.shape[0] >= q_state_dict[dst_key].shape[0]
                ):
                    q_state_dict[dst_key] = value[: q_state_dict[dst_key].shape[0]]
                    loaded["q"].add(dst_key)
                elif dst_key in q_state_dict and q_state_dict[dst_key].shape == value.shape:
                    q_state_dict[dst_key] = value
                    loaded["q"].add(dst_key)
            elif key.startswith("mask_head."):
                dst_key = key.replace("mask_head.", "", 1)
                if dst_key in mask_head_state_dict and mask_head_state_dict[dst_key].shape == value.shape:
                    mask_head_state_dict[dst_key] = value
                    loaded["mask_head"].add(dst_key)
            elif key.startswith("upscale."):
                dst_key = key.replace("upscale.", "", 1)
                if dst_key in upscale_state_dict and upscale_state_dict[dst_key].shape == value.shape:
                    upscale_state_dict[dst_key] = value
                    loaded["upscale"].add(dst_key)

        expected = {
            "q": set(q_state_dict),
            "mask_head": set(mask_head_state_dict),
            "upscale": set(upscale_state_dict),
        }
        missing = {
            component: sorted(keys - loaded[component])
            for component, keys in expected.items()
        }
        if any(missing.values()):
            raise RuntimeError(f"Incomplete EoMT decoder load from {self.eomt_weight}: {missing}")
        self.q.load_state_dict(q_state_dict, strict=True)
        self.mask_head.load_state_dict(mask_head_state_dict, strict=True)
        self.upscale.load_state_dict(upscale_state_dict, strict=True)

    def _predict(self, x):
        q = x[:, : self.num_q, :]
        class_logits = self.class_head(q)
        x = x[:, self.num_q + self.encoder.n_storage_tokens + 1 :, :]
        x = x.transpose(1, 2).reshape(x.shape[0], -1, self.h, self.w)
        mask_logits = torch.einsum("bqc, bchw -> bqhw", self.mask_head(q), self.upscale(x))
        return mask_logits, class_logits

    def forward(self, x, masks=None):
        tokens, (height, width) = self.encoder.prepare_tokens_with_masks(x, masks)
        first_query_block = len(self.encoder.blocks) - self.num_blocks
        for index, block in enumerate(self.encoder.blocks):
            positions = self.encoder.rope_embed(H=height, W=width) if self.encoder.rope_embed is not None else None
            if index == first_query_block:
                queries = self.q.weight.expand(tokens.shape[0], -1, -1)
                tokens = torch.cat((queries, tokens), dim=1)
            tokens, = block([tokens], [positions])

        x = self.encoder.norm(tokens)
        if self.transfer is not None:
            x = self.transfer(x)
        return self._predict(x)


class EoMT_ViTL(_EoMTBase):
    def __init__(
        self,
        h=42,
        w=60,
        backbone_type="dinov3_vitl16",
        num_classes=11,
        num_q=100,
        num_blocks=4,
        masked_attn_enabled=True,
        backbone_weight=None,
        eomt_weight=None,
        load_pretrained=True,
        load_eomt_decoder=False,
    ):
        super().__init__()
        self.h = h
        self.w = w
        self.backbone_type = backbone_type
        self.backbone_weight = str(Path(backbone_weight or PRETRAINED_DIR / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth").expanduser())
        self.eomt_weight = str(Path(eomt_weight or DEFAULT_EOMT_WEIGHT).expanduser())

        self.encoder = dinov3_vitl16()
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.masked_attn_enabled = masked_attn_enabled
        self.transfer = None

        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))
        self.q = nn.Embedding(num_q, self.encoder.embed_dim)
        self.class_head = nn.Linear(self.encoder.embed_dim, num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
        )
        self.upscale = self._make_upscale(self.encoder.embed_dim)

        if load_pretrained:
            self._load_backbone()
        if load_eomt_decoder:
            self._load_eomt_decoder()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.class_head.apply(weights_init)

    def _make_upscale(self, dim):
        patch_size = self.encoder.patch_embed.patch_size
        num_upscale = max(1, int(math.log2(max(patch_size[0], patch_size[1]))) - 2)
        return nn.Sequential(*[ScaleBlock(dim) for _ in range(num_upscale)])


class EoMT_ViTB(_EoMTBase):
    def __init__(
        self,
        h=42,
        w=60,
        backbone_type="dinov3_vitb16",
        num_classes=6,
        num_q=100,
        num_blocks=4,
        masked_attn_enabled=True,
        backbone_weight=None,
        eomt_weight=None,
        load_pretrained=True,
        load_eomt_decoder=False,
    ):
        super().__init__()
        self.h = h
        self.w = w
        self.backbone_type = backbone_type
        self.backbone_weight = str(Path(backbone_weight or PRETRAINED_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth").expanduser())
        self.eomt_weight = str(Path(eomt_weight or DEFAULT_EOMT_WEIGHTS["vitb16"]).expanduser())

        self.encoder = dinov3_vitb16()
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.masked_attn_enabled = masked_attn_enabled

        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))
        self.q = nn.Embedding(num_q, self.encoder.embed_dim)
        self.transfer = None
        self.class_head = nn.Linear(self.encoder.embed_dim, num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
        )
        self.upscale = self._make_upscale(self.encoder.embed_dim)

        if load_pretrained:
            self._load_backbone()
        if load_eomt_decoder:
            self._load_eomt_decoder()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.class_head.apply(weights_init)

    def _make_upscale(self, dim):
        patch_size = self.encoder.patch_embed.patch_size
        num_upscale = max(1, int(math.log2(max(patch_size[0], patch_size[1]))) - 2)
        return nn.Sequential(*[ScaleBlock(dim) for _ in range(num_upscale)])


class EoMT_ViTS(_EoMTBase):
    def __init__(
        self,
        h=42,
        w=60,
        backbone_type="dinov3_vits16",
        num_classes=6,
        num_q=100,
        num_blocks=4,
        masked_attn_enabled=True,
        backbone_weight=None,
        eomt_weight=None,
        load_pretrained=True,
        load_eomt_decoder=False,
    ):
        super().__init__()
        self.h = h
        self.w = w
        self.backbone_type = backbone_type
        self.backbone_weight = str(Path(backbone_weight or PRETRAINED_DIR / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth").expanduser())
        self.eomt_weight = str(Path(eomt_weight or DEFAULT_EOMT_WEIGHTS["vits16"]).expanduser())

        self.encoder = dinov3_vits16()
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.masked_attn_enabled = masked_attn_enabled

        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))
        self.q = nn.Embedding(num_q, self.encoder.embed_dim)
        self.transfer = None
        self.class_head = nn.Linear(self.encoder.embed_dim, num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim),
        )
        self.upscale = self._make_upscale(self.encoder.embed_dim)

        if load_pretrained:
            self._load_backbone()
        if load_eomt_decoder:
            self._load_eomt_decoder()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.class_head.apply(weights_init)

    def _make_upscale(self, dim):
        patch_size = self.encoder.patch_embed.patch_size
        num_upscale = max(1, int(math.log2(max(patch_size[0], patch_size[1]))) - 2)
        return nn.Sequential(*[ScaleBlock(dim) for _ in range(num_upscale)])
