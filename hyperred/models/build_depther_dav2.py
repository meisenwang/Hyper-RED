import sys
from pathlib import Path

import torch
import torch.nn as nn


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "depth_anything_v2" / "metric_depth") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "depth_anything_v2" / "metric_depth"))

from depth_anything_v2.metric_depth.depth_anything_v2.dpt import DPTHead
from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16, dinov3_vitl16
from HperRED.paths import PRETRAINED_ROOT

PRETRAINED_DIR = PRETRAINED_ROOT


model_configs = {
    'dinov3_vits16': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'dinov3_vitb16': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'dinov3_vitl16': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}


class _DAV2Base(nn.Module):
    encoder_type = None
    encoder_builder = None
    default_encoder_weight = None
    default_head_weight = None
    intermediate_layer_idx = None

    def __init__(
            self,
            use_bn=False,
            use_clstoken=False,
            max_depth=80.0,
            encoder_weight=None,
            head_weight=None,
            load_encoder=True,
            load_head=True,
    ):
        super().__init__()
        self.encoder_weight = str(Path(encoder_weight or self.default_encoder_weight).expanduser())
        self.head_weight = str(Path(head_weight or self.default_head_weight).expanduser())
        self.encoder = self.encoder_builder()

        self.features = model_configs[self.encoder_type]['features']
        self.out_channels = model_configs[self.encoder_type]['out_channels']

        self.max_depth = max_depth
        self.depth_head = DPTHead(
            self.encoder.embed_dim,
            self.features,
            use_bn,
            out_channels=self.out_channels,
            use_clstoken=use_clstoken,
        )

        if load_encoder:
            self._load_encoder()
        if load_head:
            self._load_head()

    def _load_encoder(self):
        if not Path(self.encoder_weight).is_file():
            raise FileNotFoundError(f"DINOv3 encoder checkpoint not found: {self.encoder_weight}")
        encoder_checkpoint = torch.load(self.encoder_weight, map_location="cpu")
        self.encoder.load_state_dict(encoder_checkpoint, strict=True)

    def _load_head(self):
        if not Path(self.head_weight).is_file():
            raise FileNotFoundError(f"Depth Anything V2 metric head checkpoint not found: {self.head_weight}")
        head_checkpoint = torch.load(self.head_weight, map_location="cpu")
        head_state = {
            key[len("depth_head.") :]: value
            for key, value in head_checkpoint.items()
            if key.startswith("depth_head.")
        }
        expected = self.depth_head.state_dict()
        missing = sorted(set(expected) - set(head_state))
        unexpected = sorted(set(head_state) - set(expected))
        shape_mismatches = [
            key
            for key in sorted(set(expected) & set(head_state))
            if expected[key].shape != head_state[key].shape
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
                f"Depth head checkpoint does not exactly match {self.encoder_type} "
                f"({'; '.join(details)})"
            )
        self.depth_head.load_state_dict(head_state, strict=True)

    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 16, x.shape[-1] // 16
        features = self.encoder.get_intermediate_layers(x, n=self.intermediate_layer_idx[self.encoder_type])
        depth = self.depth_head(features, patch_h, patch_w) * self.max_depth
        return depth.squeeze(1)


class DAV2_ViTS(_DAV2Base):
    encoder_type = "dinov3_vits16"
    encoder_builder = staticmethod(dinov3_vits16)
    default_encoder_weight = PRETRAINED_DIR / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
    default_head_weight = PRETRAINED_DIR / "depth_anything_v2_metric_vkitti_vits.pth"
    intermediate_layer_idx = {"dinov3_vits16": [2, 5, 8, 11]}


class DAV2_ViTB(_DAV2Base):
    encoder_type = "dinov3_vitb16"
    encoder_builder = staticmethod(dinov3_vitb16)
    default_encoder_weight = PRETRAINED_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
    default_head_weight = PRETRAINED_DIR / "depth_anything_v2_metric_vkitti_vitb.pth"
    intermediate_layer_idx = {"dinov3_vitb16": [2, 5, 8, 11]}


class DAV2_ViTL(_DAV2Base):
    encoder_type = "dinov3_vitl16"
    encoder_builder = staticmethod(dinov3_vitl16)
    default_encoder_weight = PRETRAINED_DIR / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    default_head_weight = PRETRAINED_DIR / "depth_anything_v2_metric_vkitti_vitl.pth"
    intermediate_layer_idx = {"dinov3_vitl16": [4, 11, 17, 23]}


def build_dav2_depther(arch="vits16", **kwargs):
    if arch == "vits16":
        return DAV2_ViTS(**kwargs)
    if arch == "vitb16":
        return DAV2_ViTB(**kwargs)
    if arch == "vitl16":
        return DAV2_ViTL(**kwargs)
    raise ValueError(f"Unsupported DAv2 DINOv3 arch: {arch}")


class DepthCalibrationWrapper(nn.Module):
    """Preserve the fixed output transform stored in full-training checkpoints."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("depth_scale", torch.tensor(1.0))
        self.register_buffer("depth_bias", torch.tensor(0.0))

    @property
    def encoder(self):
        return self.model.encoder

    def forward(self, x):
        depth = self.model(x)
        return depth * self.depth_scale + self.depth_bias


def load_model_state_compat(model, state_dict):
    """Strictly load either a bare DAv2 state or a calibration-wrapper state."""
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Depth checkpoint must contain a non-empty model state dictionary")
    current = model.state_dict()
    model_keys = set(current)
    if any(key.startswith("model.") for key in model_keys) and not any(key.startswith("model.") for key in state_dict):
        wrapped = {
            key if key in {"depth_scale", "depth_bias"} else f"model.{key}": value
            for key, value in state_dict.items()
        }
        required = {key for key in model_keys if key.startswith("model.")}
        missing = sorted(required - set(wrapped))
        unexpected = sorted(set(wrapped) - model_keys)
        shape_mismatches = [
            key
            for key in sorted(set(wrapped) & model_keys)
            if wrapped[key].shape != current[key].shape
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
                "Bare depth checkpoint does not exactly match the wrapped base model "
                f"({'; '.join(details)})"
            )
        current.update(wrapped)
        model.load_state_dict(current, strict=True)
        return
    model.load_state_dict(state_dict, strict=True)
