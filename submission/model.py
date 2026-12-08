# Generated from image2gps commit 5035832d63c3f7ab3d052745c762c74ca405c209.
# Regenerate from the matching training checkout; do not edit generated code.
from __future__ import annotations

import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights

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


def projection(input_size, output_size):
    return nn.Sequential(
        nn.Linear(input_size, output_size),
        nn.LayerNorm(output_size),
        nn.GELU(),
        nn.Dropout(0.2),
    )


DINO_POOLING = ("quadrants", "gem", "gem-strips", "gem-strips-spatial")


DINO_GPS_CORRECTIONS = ("none", "yaw", "strips", "strips-yaw", "strips-film", "fusion", "fusion-film")


class Dinov2ImageGPSModel(nn.Module):
    def __init__(self, *, config=None, pooling="quadrants", contiguous_pooling=True,
                 shared_residual=False, gps_correction="none", zone_grid=None, heading_gem=False,
                 zone_refiner_widths=(128,)):
        super().__init__()
        if pooling not in DINO_POOLING:
            raise ValueError(f"Unsupported DINOv2 pooling: {pooling!r}")
        if gps_correction not in DINO_GPS_CORRECTIONS:
            raise ValueError(f"Unsupported DINOv2 GPS correction: {gps_correction!r}")
        if gps_correction.startswith("strips") and pooling not in ("gem-strips", "gem-strips-spatial"):
            raise ValueError("Strip-based GPS correction requires DINOv2 horizontal strip pooling")
        if gps_correction.startswith("fusion") and pooling == "quadrants":
            raise ValueError("Fused GPS correction requires DINOv2 GeM features")
        if zone_grid is not None and (pooling == "quadrants" or gps_correction != "none"):
            raise ValueError("Zone prediction requires GeM pooling with no GPS correction")
        if heading_gem and pooling == "quadrants":
            raise ValueError("Heading GeM requires GeM pooling")
        self.pooling = pooling
        self.contiguous_pooling = contiguous_pooling
        self.gps_correction = gps_correction
        self.backbone = TorchDinov2(config)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.hidden_size = self.backbone.config.hidden_size
        self.shared = projection(self.hidden_size, 256)
        self.location = nn.Linear(256, 2)
        self.heading_spatial = projection(4 * self.hidden_size, 128)
        self.heading = nn.Linear(256 + 128, 2)
        self.register_parameter(
            "heading_gem_weight",
            nn.Parameter(torch.zeros(2, self.hidden_size)) if heading_gem else None,
        )
        self.register_parameter(
            "location_gem_weight",
            nn.Parameter(torch.zeros(2, self.hidden_size)) if pooling != "quadrants" else None,
        )
        self.register_parameter(
            "location_spatial_weight",
            nn.Parameter(torch.zeros(2, 4 * self.hidden_size)) if pooling == "gem-strips-spatial" else None,
        )
        self.shared_residual = None
        if shared_residual:
            # Start at the shallow model's predictions and preserve its dropout RNG.
            with torch.random.fork_rng(devices=[]):
                update = nn.Linear(256, 256)
            nn.init.zeros_(update.weight)
            nn.init.zeros_(update.bias)
            self.shared_residual = nn.Sequential(nn.LayerNorm(256), nn.GELU(), update)
        if gps_correction == "yaw":
            self.gps_yaw_gain = nn.Parameter(torch.zeros(256, 2))
        if gps_correction.startswith("strips"):
            with torch.random.fork_rng(devices=[]):
                self.gps_strips = nn.Sequential(
                    nn.Linear(4 * self.hidden_size, 64), nn.LayerNorm(64), nn.GELU(),
                )
                self.gps_update = nn.Sequential(nn.Linear(64 + 2, 128), nn.GELU(), nn.Linear(128, 2))
            nn.init.zeros_(self.gps_update[-1].weight)
            nn.init.zeros_(self.gps_update[-1].bias)
        if gps_correction == "strips-film":
            self.gps_film = nn.Parameter(torch.zeros(128, 2))
        if gps_correction.startswith("fusion"):
            width = 256 + self.hidden_size
            with torch.random.fork_rng(devices=[]):
                self.gps_fusion = nn.Sequential(
                    nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 2),
                )
            nn.init.zeros_(self.gps_fusion[-1].weight)
            nn.init.zeros_(self.gps_fusion[-1].bias)
            if gps_correction == "fusion-film":
                self.gps_film = nn.Parameter(torch.zeros(2 * width, 2))
        self.zone_grid = zone_grid
        if zone_grid is not None:
            cells = torch.tensor(zone_grid["cells"], dtype=torch.long)
            self.zone_width = zone_grid["width"]
            self.zone_mode = zone_grid.get("mode", "hard")
            if self.zone_mode not in ("hard", "soft"):
                raise ValueError(f"Unsupported GPS zone mode: {self.zone_mode!r}")
            self.register_buffer("zone_cells", cells)
            if self.zone_mode == "hard":
                self.register_buffer("zone_centers", (cells.float() + 0.5) * self.zone_width)
            rng_state = torch.get_rng_state() if self.zone_mode == "soft" else None
            width = 256 + self.hidden_size
            self.zone_classifier = nn.Linear(width, len(cells))
            self.zone_refiner_widths = tuple(zone_refiner_widths)
            if not self.zone_refiner_widths or any(size < 1 for size in self.zone_refiner_widths):
                raise ValueError("Zone refiner requires positive hidden widths")
            layers = []
            input_width = width + len(cells)
            for hidden_width in self.zone_refiner_widths:
                layers.extend((nn.Linear(input_width, hidden_width), nn.LayerNorm(hidden_width), nn.GELU()))
                input_width = hidden_width
            self.zone_refiner = nn.Sequential(*layers, nn.Linear(input_width, 2))
            if rng_state is not None:
                torch.set_rng_state(rng_state)
                nn.init.zeros_(self.zone_refiner[-1].weight)
                nn.init.zeros_(self.zone_refiner[-1].bias)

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
        if self.shared_residual is not None:
            shared = shared + self.shared_residual(shared)
        spatial_features = embeddings[:, self.hidden_size:spatial_end]
        gem = embeddings[:, spatial_end:]
        yaw_conditioned = self.gps_correction in ("yaw", "strips-yaw", "strips-film", "fusion-film")
        if include_heading or yaw_conditioned:
            spatial = self.heading_spatial(spatial_features)
            heading = self.heading(torch.cat((shared, spatial), dim=1))
            if self.heading_gem_weight is not None:
                # Equivalent to appending GeM to the heading input with zero-initialized columns.
                heading = heading + F.linear(gem, self.heading_gem_weight)
        yaw = F.normalize(heading.detach(), dim=1) if yaw_conditioned else None
        gps_features = shared
        if self.gps_correction == "yaw":
            gps_features = shared * (1 + F.linear(yaw, self.gps_yaw_gain))
        fused = None
        if self.gps_correction.startswith("fusion"):
            fused = torch.cat((gps_features, gem), dim=1)
            if self.gps_correction == "fusion-film":
                gain, shift = F.linear(yaw, self.gps_film).chunk(2, dim=1)
                fused = fused * (1 + gain) + shift
            gps_features, gem = fused.split((gps_features.size(1), gem.size(1)), dim=1)
        position = self.location(gps_features)
        if self.location_spatial_weight is not None:
            position = position + F.linear(spatial_features, self.location_spatial_weight)
        if self.location_gem_weight is not None:
            position = position + F.linear(gem, self.location_gem_weight)
        if fused is not None:
            position = position + self.gps_fusion(fused)
        if self.gps_correction.startswith("strips"):
            strips = self.gps_strips(spatial_features)
            if self.gps_correction == "strips-film":
                gain, shift = F.linear(yaw, self.gps_film).chunk(2, dim=1)
                strips = strips * (1 + gain) + shift
            yaw_input = yaw if self.gps_correction == "strips-yaw" else strips.new_zeros((len(strips), 2))
            position = position + self.gps_update(torch.cat((strips, yaw_input), dim=1))
        outputs = {"position": position}
        if self.zone_grid is not None:
            features = torch.cat((gps_features, gem), dim=1)
            logits = self.zone_classifier(features)
            refinement = self.zone_refiner(torch.cat((features, logits.softmax(dim=1)), dim=1))
            top_zone = logits.argmax(dim=1)
            if self.zone_mode == "soft":
                outputs["position"] = position + refinement
            else:
                local_offset = torch.tanh(position + refinement) * (self.zone_width / 2)
                outputs["position"] = self.zone_centers[top_zone] + local_offset
                outputs["zone_offset"] = local_offset
            outputs.update(zone_logits=logits, zone_index=top_zone)
        if include_heading:
            outputs["heading"] = heading
        return outputs

    def forward(self, images, *, include_heading: bool = True):
        return self.predict_embeddings(self.encode(images), include_heading=include_heading)


EARTH_RADIUS_M = 6_371_008.8


def wrap_longitude(degrees: float) -> float:
    return (degrees + 180) % 360 - 180


@dataclass(frozen=True)
class GPSFrame:
    latitude: float
    longitude: float
    scale_m: float

    @classmethod
    def fit(cls, training: list[Sample]):
        latitude = math.fsum(sample.gps[0] for sample in training) / len(training)
        angles = [math.radians(sample.gps[1]) for sample in training]
        longitude = math.degrees(math.atan2(
            math.fsum(map(math.sin, angles)), math.fsum(map(math.cos, angles))
        ))
        if abs(latitude) > 89.9:
            raise ValueError("The local GPS projection requires a training origin away from the poles")
        origin = cls(latitude, longitude, 1.0)
        squared_m = math.fsum(
            east * east + north * north for east, north in (origin.encode(s.gps) for s in training)
        )
        return cls(latitude, longitude, max(1.0, math.sqrt(squared_m / (2 * len(training)))))

    def encode(self, gps: tuple[float, float]) -> tuple[float, float]:
        latitude, longitude = gps
        north = EARTH_RADIUS_M * math.radians(latitude - self.latitude)
        east = EARTH_RADIUS_M * math.radians(wrap_longitude(longitude - self.longitude))
        east *= math.cos(math.radians(self.latitude))
        return east / self.scale_m, north / self.scale_m

    def decode(self, position: tuple[float, float]) -> tuple[float, float]:
        east, north = position
        latitude = self.latitude + math.degrees(north * self.scale_m / EARTH_RADIUS_M)
        east_radius = EARTH_RADIUS_M * math.cos(math.radians(self.latitude))
        longitude = self.longitude + math.degrees(east * self.scale_m / east_radius)
        return max(-90.0, min(90.0, latitude)), wrap_longitude(longitude)


SubmissionBackbone = Dinov2ImageGPSModel
MODEL_KWARGS = {'config': {'_name_or_path': 'facebook/dinov2-small',
            'add_cross_attention': False,
            'apply_layernorm': True,
            'architectures': ['Dinov2Model'],
            'attention_probs_dropout_prob': 0.0,
            'attn_implementation': None,
            'bad_words_ids': None,
            'begin_suppress_tokens': None,
            'bos_token_id': None,
            'chunk_size_feed_forward': 0,
            'cross_attention_hidden_size': None,
            'decoder_start_token_id': None,
            'diversity_penalty': 0.0,
            'do_sample': False,
            'drop_path_rate': 0.0,
            'dtype': 'float32',
            'early_stopping': False,
            'encoder_no_repeat_ngram_size': 0,
            'eos_token_id': None,
            'exponential_decay_length_penalty': None,
            'finetuning_task': None,
            'forced_bos_token_id': None,
            'forced_eos_token_id': None,
            'hidden_act': 'gelu',
            'hidden_dropout_prob': 0.0,
            'hidden_size': 384,
            'id2label': {0: 'LABEL_0', 1: 'LABEL_1'},
            'image_size': 518,
            'initializer_range': 0.02,
            'is_decoder': False,
            'is_encoder_decoder': False,
            'label2id': {'LABEL_0': 0, 'LABEL_1': 1},
            'layer_norm_eps': 1e-06,
            'layerscale_value': 1.0,
            'length_penalty': 1.0,
            'max_length': 20,
            'min_length': 0,
            'mlp_ratio': 4,
            'model_type': 'dinov2',
            'no_repeat_ngram_size': 0,
            'num_attention_heads': 6,
            'num_beam_groups': 1,
            'num_beams': 1,
            'num_channels': 3,
            'num_hidden_layers': 12,
            'num_return_sequences': 1,
            'out_features': ['stage12'],
            'out_indices': [12],
            'output_attentions': False,
            'output_hidden_states': False,
            'output_scores': False,
            'pad_token_id': None,
            'patch_size': 14,
            'prefix': None,
            'problem_type': None,
            'pruned_heads': {},
            'qkv_bias': True,
            'remove_invalid_values': False,
            'repetition_penalty': 1.0,
            'reshape_hidden_states': True,
            'return_dict': True,
            'return_dict_in_generate': False,
            'sep_token_id': None,
            'stage_names': ['stem',
                            'stage1',
                            'stage2',
                            'stage3',
                            'stage4',
                            'stage5',
                            'stage6',
                            'stage7',
                            'stage8',
                            'stage9',
                            'stage10',
                            'stage11',
                            'stage12'],
            'suppress_tokens': None,
            'task_specific_params': None,
            'temperature': 1.0,
            'tf_legacy_loss': False,
            'tie_encoder_decoder': False,
            'tie_word_embeddings': True,
            'tokenizer_class': None,
            'top_k': 50,
            'top_p': 1.0,
            'torchscript': False,
            'transformers_version': '4.57.1',
            'typical_p': 1.0,
            'use_bfloat16': False,
            'use_mask_token': True,
            'use_swiglu_ffn': False},
 'contiguous_pooling': True,
 'gps_correction': 'none',
 'heading_gem': False,
 'pooling': 'gem-strips',
 'shared_residual': False,
 'zone_grid': {'cells': [[-2, -4],
                         [-2, -3],
                         [-2, -2],
                         [-2, -1],
                         [-2, 0],
                         [-2, 1],
                         [-1, -4],
                         [-1, -1],
                         [-1, 0],
                         [-1, 1],
                         [-1, 2],
                         [-1, 3],
                         [0, -4],
                         [0, -3],
                         [0, -2],
                         [0, -1],
                         [0, 0],
                         [0, 1],
                         [0, 2],
                         [1, -3],
                         [1, -2],
                         [1, -1],
                         [1, 1],
                         [1, 2],
                         [2, -2],
                         [2, -1],
                         [2, 2],
                         [3, -1],
                         [3, 0],
                         [3, 1],
                         [3, 2]],
               'mode': 'soft',
               'size_m': 40.0,
               'width': 0.5668304792969843},
 'zone_refiner_widths': (128,)}
GPS_FRAME = {'latitude': 39.951683949071864,
 'longitude': -75.19180419884495,
 'scale_m': 70.56783546574682}
RETRIEVAL = {'database_size': 6507,
 'database_splits': ('train', 'validation'),
 'descriptor_width': 2560,
 'geo_weight': 0.5,
 'heading_bins': 36,
 'heading_bonus': 0.03,
 'heading_source': 'dedicated',
 'k': 10,
 'parts': ('cls', 'gem', 'strips'),
 'photos_only': False,
 'retrieval_weight': 0.8,
 'temperature': 0.005,
 'video_count': 4871,
 'video_penalty': 0.03}

def retrieval_descriptor(features, hidden_size, parts):
    """L2-normalize each feature part, concatenate, and L2-normalize again."""
    spans = {
        "cls": (0, hidden_size),
        "strips": (hidden_size, 5 * hidden_size),
        "gem": (5 * hidden_size, 6 * hidden_size),
    }
    pieces = [F.normalize(features[:, spans[p][0]:spans[p][1]], dim=1) for p in parts]
    return F.normalize(torch.cat(pieces, dim=1), dim=1)


class Model(SubmissionBackbone):
    """Course entry point: frozen DINOv2 features (+ the regression model's hidden layer) ->
    k-NN GPS retrieval, blended with the regression prediction.

    The retrieval database (descriptors of labeled training images and their local
    east/north positions) is stored as fixed-shape buffers in model.pt. Inference
    uses only the input images; the evaluator's GPS labels are never seen here.
    """

    def __init__(self):
        super().__init__(**MODEL_KWARGS)
        self.gps_frame = GPSFrame(**GPS_FRAME)
        size, width = RETRIEVAL["database_size"], RETRIEVAL["descriptor_width"]
        self.register_buffer("retrieval_descriptors", torch.zeros(size, width))
        self.register_buffer("retrieval_positions", torch.zeros(size, 2))
        if RETRIEVAL.get("video_penalty", 0.0):
            # -video_penalty for video-frame entries, 0 for photos: a photo match is preferred unless
            # a video frame is clearly more similar.
            self.register_buffer("retrieval_offsets", torch.zeros(size))
        if RETRIEVAL.get("heading_bonus", 0.0):
            # Recorded compass heading of each entry as (sin, cos). The similarity gains
            # heading_bonus x (predicted query heading . entry heading): matches facing the way the
            # model thinks the photo faces are preferred. The predicted vector is left unnormalized,
            # so a less confident heading prediction has less effect.
            self.register_buffer("retrieval_headings", torch.zeros(size, 2))
            if RETRIEVAL["heading_source"] == "dedicated":
                # Separate heading predictor: standardized features -> 36 ten-degree direction bins.
                # Its prediction is the probability-weighted mean (sin, cos) of the bins.
                width, bins = 6 * self.hidden_size, RETRIEVAL["heading_bins"]
                self.heading_net = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 512), nn.GELU(),
                                                 nn.Dropout(0.2), nn.Linear(512, bins))
                self.register_buffer("heading_mean", torch.zeros(width))
                self.register_buffer("heading_std", torch.ones(width))
                self.register_buffer("heading_bins", torch.zeros(bins, 2))
        self.eval()

    def predict_heading(self, embeddings):
        logits = self.heading_net((embeddings - self.heading_mean) / self.heading_std)
        return logits.softmax(dim=1) @ self.heading_bins

    def retrieve(self, embeddings, heading=None):
        query = retrieval_descriptor(embeddings, self.hidden_size, RETRIEVAL["parts"])
        geo_weight = RETRIEVAL.get("geo_weight", 0.0)
        if geo_weight:
            # Geo-aware descriptor: append the trained regression model's 256-d hidden layer.
            hidden = F.normalize(self.shared(embeddings[:, :self.hidden_size]), dim=1)
            query = F.normalize(torch.cat((query, geo_weight * hidden), dim=1), dim=1)
        similarities = query @ self.retrieval_descriptors.T
        if RETRIEVAL.get("video_penalty", 0.0):
            similarities = similarities + self.retrieval_offsets
        if RETRIEVAL.get("heading_bonus", 0.0):
            similarities = similarities + RETRIEVAL["heading_bonus"] * (heading @ self.retrieval_headings.T)
        top, index = similarities.topk(RETRIEVAL["k"], dim=1)
        weights = torch.softmax(top / RETRIEVAL["temperature"], dim=1)
        return (weights.unsqueeze(-1) * self.retrieval_positions[index]).sum(dim=1)

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        if not self.retrieval_descriptors.abs().sum() > 0:
            raise ValueError("The retrieval database was not loaded from model.pt.")
        if RETRIEVAL.get("video_count") and int((self.retrieval_offsets != 0).sum()) != RETRIEVAL["video_count"]:
            raise ValueError("The retrieval similarity offsets were not loaded from model.pt.")
        use_heading = bool(RETRIEVAL.get("heading_bonus", 0.0))
        dedicated = use_heading and RETRIEVAL["heading_source"] == "dedicated"
        if use_heading and not self.retrieval_headings.abs().sum() > 0:
            raise ValueError("The retrieval headings were not loaded from model.pt.")
        if dedicated and not self.heading_bins.abs().sum() > 0:
            raise ValueError("The heading predictor was not loaded from model.pt.")
        embeddings = self.encode(batch.to("cpu"))
        outputs = self.predict_embeddings(embeddings, include_heading=use_heading and not dedicated)
        heading = self.predict_heading(embeddings) if dedicated else outputs.get("heading")
        retrieved = self.retrieve(embeddings, heading)
        alpha = RETRIEVAL["retrieval_weight"]
        if alpha < 1:
            regressed = outputs["position"]
            positions = alpha * retrieved + (1 - alpha) * regressed
        else:
            positions = retrieved
        if not torch.isfinite(positions).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(position)) for position in positions.cpu().tolist()]


def get_model():
    return Model()
