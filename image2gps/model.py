"""A shared visual encoder with separate location and heading heads."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


def projection(input_size, output_size):
    return nn.Sequential(
        nn.Linear(input_size, output_size),
        nn.LayerNorm(output_size),
        nn.GELU(),
        nn.Dropout(0.2),
    )


class ImageGPSModel(nn.Module):
    def __init__(self, *, pretrained: bool = True, fine_tune: bool = False, fine_tune_layer3: bool = False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.shared = projection(self.backbone.fc.in_features, 256)
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        if fine_tune or fine_tune_layer3:
            self.backbone.layer4.requires_grad_(True)
        if fine_tune_layer3:
            self.backbone.layer3.requires_grad_(True)
        self.location = nn.Linear(256, 2)
        self.heading = nn.Linear(256, 2)

    def train(self, mode: bool = True):
        super().train(mode)
        # Use the pretrained batch-norm statistics while fine-tuning the convolutional weights.
        self.backbone.eval()
        return self

    def forward(self, images, *, include_heading: bool = True):
        features = self.shared(self.backbone(images))
        outputs = {"position": self.location(features)}
        if include_heading:
            outputs["heading"] = self.heading(features)
        return outputs


DINO_POOLING = ("quadrants", "gem", "gem-strips", "gem-strips-spatial")


class Dinov2ImageGPSModel(nn.Module):
    def __init__(self, *, config=None, pooling="quadrants", contiguous_pooling=True):
        super().__init__()
        if pooling not in DINO_POOLING:
            raise ValueError(f"Unsupported DINOv2 pooling: {pooling!r}")
        self.pooling = pooling
        self.contiguous_pooling = contiguous_pooling
        try:
            from transformers import Dinov2Config, Dinov2Model
        except ImportError as error:
            raise ValueError("DINOv2 requires Transformers. Install requirements-dino.txt.") from error

        if config is None:
            self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-small", use_safetensors=True)
        else:
            self.backbone = Dinov2Model(Dinov2Config.from_dict(config))
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.hidden_size = self.backbone.config.hidden_size
        self.shared = projection(self.hidden_size, 256)
        self.location = nn.Linear(256, 2)
        self.heading_spatial = projection(4 * self.hidden_size, 128)
        self.heading = nn.Linear(256 + 128, 2)
        self.register_parameter(
            "location_gem_weight",
            nn.Parameter(torch.zeros(2, self.hidden_size)) if pooling != "quadrants" else None,
        )
        self.register_parameter(
            "location_spatial_weight",
            nn.Parameter(torch.zeros(2, 4 * self.hidden_size)) if pooling == "gem-strips-spatial" else None,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def encode(self, images):
        tokens = self.backbone(pixel_values=images).last_hidden_state
        patch = self.backbone.config.patch_size
        rows, columns = images.shape[-2] // patch, images.shape[-1] // patch
        patches = tokens[:, 1:].reshape(len(images), rows, columns, self.hidden_size).permute(0, 3, 1, 2)
        spatial_shape = (1, 4) if self.pooling in ("gem-strips", "gem-strips-spatial") else (2, 2)
        # MPS adaptive pooling needs contiguous channels-first storage for this token grid.
        spatial_input = patches.contiguous() if self.contiguous_pooling else patches
        heading_features = F.adaptive_avg_pool2d(spatial_input, spatial_shape).flatten(1)
        features = [tokens[:, 0], heading_features]
        if self.location_gem_weight is not None:
            # DINO patch features are signed. Softplus makes them positive before p=3 pooling.
            gem = F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3)
            features.append(F.layer_norm(gem, (self.hidden_size,)))
        return torch.cat(features, dim=1)

    def predict_embeddings(self, embeddings, *, include_heading=True):
        spatial_end = 5 * self.hidden_size
        shared = self.shared(embeddings[:, :self.hidden_size])
        position = self.location(shared)
        spatial_features = embeddings[:, self.hidden_size:spatial_end]
        if self.location_spatial_weight is not None:
            position = position + F.linear(spatial_features, self.location_spatial_weight)
        if self.location_gem_weight is not None:
            position = position + F.linear(embeddings[:, spatial_end:], self.location_gem_weight)
        outputs = {"position": position}
        if include_heading:
            spatial = self.heading_spatial(spatial_features)
            outputs["heading"] = self.heading(torch.cat((shared, spatial), dim=1))
        return outputs

    def forward(self, images, *, include_heading: bool = True):
        return self.predict_embeddings(self.encode(images), include_heading=include_heading)
