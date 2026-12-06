"""PyTorch-only inference encoder for the standard DINOv2 checkpoint format.

The layout matches Transformers 4.57.1 DINOv2 parameter names. Only ordinary
RGB inference is implemented. See transformers/models/dinov2/modeling_dinov2.py
and https://github.com/facebookresearch/dinov2 for the reference architecture.
"""

from types import SimpleNamespace
import math

import torch
from torch import nn
from torch.nn import functional as F


class DinoEmbeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch_size = cfg.patch_size
        self.grid_size = cfg.image_size // cfg.patch_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))
        if cfg.use_mask_token:
            self.mask_token = nn.Parameter(torch.zeros(1, cfg.hidden_size))
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, 1 + self.grid_size ** 2, cfg.hidden_size)
        )
        self.patch_embeddings = nn.Module()
        self.patch_embeddings.projection = nn.Conv2d(
            cfg.num_channels, cfg.hidden_size, cfg.patch_size, stride=cfg.patch_size
        )

    def forward(self, images):
        patches = self.patch_embeddings.projection(images)
        batch, channels, height, width = patches.shape
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1),
                            patches.flatten(2).transpose(1, 2)), dim=1)
        position = self.position_embeddings
        if (height, width) != (self.grid_size, self.grid_size):
            grid = position[:, 1:].reshape(1, self.grid_size, self.grid_size, channels)
            grid = F.interpolate(
                grid.permute(0, 3, 1, 2).float(),
                size=(height, width), mode="bicubic", align_corners=False,
            ).to(position.dtype)
            position = torch.cat((position[:, :1], grid.flatten(2).transpose(1, 2)), dim=1)
        return tokens + position


class DinoSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // self.heads
        self.query = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.qkv_bias)
        self.key = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.qkv_bias)
        self.value = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=cfg.qkv_bias)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        shape = (batch, length, self.heads, self.head_dim)
        q = self.query(tokens).reshape(shape).transpose(1, 2)
        k = self.key(tokens).reshape(shape).transpose(1, 2)
        v = self.value(tokens).reshape(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v)
        return attended.transpose(1, 2).reshape(batch, length, width)


class DinoAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = DinoSelfAttention(cfg)
        self.output = nn.Module()
        self.output.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)

    def forward(self, tokens):
        return self.output.dense(self.attention(tokens))


class DinoLayerScale(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(cfg.hidden_size) * cfg.layerscale_value)

    def forward(self, tokens):
        return tokens * self.lambda1


class DinoMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = int(cfg.hidden_size * cfg.mlp_ratio)
        self.fc1 = nn.Linear(cfg.hidden_size, width)
        self.fc2 = nn.Linear(width, cfg.hidden_size)

    def forward(self, tokens):
        return self.fc2(F.gelu(self.fc1(tokens)))


class DinoBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.attention = DinoAttention(cfg)
        self.layer_scale1 = DinoLayerScale(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = DinoMLP(cfg)
        self.layer_scale2 = DinoLayerScale(cfg)

    def forward(self, tokens):
        tokens = tokens + self.layer_scale1(self.attention(self.norm1(tokens)))
        return tokens + self.layer_scale2(self.mlp(self.norm2(tokens)))


class TorchDinov2(nn.Module):
    """Inference-only encoder whose state_dict keys match Rahul's DINOv2 model."""

    def __init__(self, config):
        super().__init__()
        if config is None:
            raise ValueError("The submission requires the saved DINOv2 configuration.")
        cfg = SimpleNamespace(**config)
        # Fail on architectures whose inference behavior differs from this port.
        if (cfg.model_type != "dinov2" or cfg.hidden_act != "gelu"
                or cfg.use_swiglu_ffn or cfg.pruned_heads
                or not isinstance(cfg.image_size, int) or not isinstance(cfg.patch_size, int)
                or cfg.hidden_size % cfg.num_attention_heads):
            raise ValueError("Unsupported DINOv2 configuration; update and verify the adapter.")
        self.config = cfg
        self.embeddings = DinoEmbeddings(cfg)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(DinoBlock(cfg) for _ in range(cfg.num_hidden_layers))
        self.layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, *, pixel_values):
        if self.training:
            raise RuntimeError("TorchDinov2 is for evaluation only.")
        tokens = self.embeddings(pixel_values)
        for block in self.encoder.layer:
            tokens = block(tokens)
        return SimpleNamespace(last_hidden_state=self.layernorm(tokens))
