"""A shared visual encoder with separate location and heading heads."""

from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


class ImageGPSModel(nn.Module):
    def __init__(self, *, pretrained: bool = True, fine_tune: bool = False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.shared = nn.Sequential(
            nn.Linear(self.backbone.fc.in_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        if fine_tune:
            self.backbone.layer4.requires_grad_(True)
        self.location = nn.Linear(256, 2)
        self.heading = nn.Linear(256, 2)

    def train(self, mode: bool = True):
        super().train(mode)
        # Use the pretrained batch-norm statistics even when fine-tuning layer4.
        self.backbone.eval()
        return self

    def forward(self, images, *, include_heading: bool = True):
        features = self.shared(self.backbone(images))
        outputs = {"position": self.location(features)}
        if include_heading:
            outputs["heading"] = self.heading(features)
        return outputs
