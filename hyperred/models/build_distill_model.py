from pathlib import Path

import torch
from torch import nn

from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16, dinov3_vitl16
from HperRED.paths import PRETRAINED_ROOT


MODEL_BUILDERS = {
    "vits16": dinov3_vits16,
    "vitb16": dinov3_vitb16,
    "vitl16": dinov3_vitl16,
}

DEFAULT_CHECKPOINTS = {
    "vits16": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}


class DistillEncoder(nn.Module):
    def __init__(
        self,
        arch="vitl16",
        checkpoint_path=None,
    ):
        """Initialize the image and event encoders from the same DINOv3 checkpoint."""
        super().__init__()
        if arch not in MODEL_BUILDERS:
            raise ValueError(f"Unsupported DINOv3 arch: {arch}. Choose from {sorted(MODEL_BUILDERS)}")

        self.arch = arch
        model_builder = MODEL_BUILDERS[arch]
        self.image_encoder = model_builder()
        self.event_encoder = model_builder()

        if checkpoint_path is None:
            checkpoint_path = PRETRAINED_ROOT / DEFAULT_CHECKPOINTS[arch]
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        self.load_pretrained()
        for p in self.image_encoder.parameters():
            p.requires_grad = False
        for p in self.event_encoder.parameters():
            p.requires_grad = False

    def load_pretrained(self):
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"DINOv3 checkpoint not found: {self.checkpoint_path}. "
                "Pass --checkpoint-path to pretrain_ddp.py or place the official "
                f"{DEFAULT_CHECKPOINTS[self.arch]} under HPERRED_PRETRAINED_ROOT."
            )
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        self.image_encoder.load_state_dict(checkpoint, strict=True)
        self.event_encoder.load_state_dict(checkpoint, strict=True)

    def forward(self, images, events):
        """Return DINOv3 feature dictionaries for the image teacher and event student, in that order."""
        image_embeddings_dict = self.image_encoder.forward_features(images)
        event_embeddings_dict = self.event_encoder.forward_features(events)
        return image_embeddings_dict, event_embeddings_dict


if __name__ == "__main__":
    distill_encoder = DistillEncoder()
    images = torch.rand((4,3,640,480))
    events = torch.rand((4,3,640,480))
    image_embeddings_dict, event_embeddings_dict = distill_encoder(images,events)
    print(image_embeddings_dict['x_norm_patchtokens'].shape,event_embeddings_dict['x_norm_patchtokens'].shape)
