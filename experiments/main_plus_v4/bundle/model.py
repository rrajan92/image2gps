from __future__ import annotations

from dataclasses import dataclass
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



def projection(input_size, output_size):
    return nn.Sequential(
        nn.Linear(input_size, output_size),
        nn.LayerNorm(output_size),
        nn.GELU(),
        nn.Dropout(0.2),
    )



SALAD_CONFIG = dict(
    model_type="dinov2", hidden_act="gelu", use_swiglu_ffn=False, pruned_heads={},
    image_size=224, patch_size=14, hidden_size=768, num_attention_heads=12,
    use_mask_token=True, num_channels=3, mlp_ratio=4, layerscale_value=1,
    layer_norm_eps=1e-6, qkv_bias=True, num_hidden_layers=12,
)


class SaladAggregation(nn.Module):
    """Aggregate ViT-B/14 tokens using the published SALAD weights."""

    def __init__(self):
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256))
        self.cluster_features = nn.Sequential(
            nn.Conv2d(768, 512, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(512, 128, 1),
        )
        self.score = nn.Sequential(
            nn.Conv2d(768, 512, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(512, 64, 1),
        )
        self.dust_bin = nn.Parameter(torch.ones(()))

    def forward(self, patches, cls):
        scores = self.score(patches).flatten(2)
        batch, clusters, tokens = scores.shape
        scores = torch.cat((scores, self.dust_bin.expand(batch, 1, tokens)), dim=1)
        log_mass = -math.log(tokens + clusters)
        row_mass = scores.new_full((clusters + 1,), log_mass)
        row_mass[-1] += math.log(tokens - clusters)
        column_dual = scores.new_zeros(batch, 1, tokens)
        for _ in range(3):
            row_dual = row_mass[None, :, None] - (scores + column_dual).logsumexp(dim=2, keepdim=True)
            column_dual = log_mass - (scores + row_dual).logsumexp(dim=1, keepdim=True)
        assignment = (scores + row_dual + column_dual - log_mass).exp()[:, :-1]
        local = torch.bmm(self.cluster_features(patches).flatten(2), assignment.transpose(1, 2))
        return F.normalize(torch.cat((
            F.normalize(self.token_features(cls), dim=1),
            F.normalize(local, dim=1).flatten(1),
        ), dim=1), dim=1)



class SaladHeads(nn.Module):
    def __init__(self, zones, width):
        super().__init__()
        self.register_buffer("zone_cells", zones)
        self.zone_width, self.zone_mode = width, "soft"
        self.shared = projection(768, 256)
        self.location = nn.Linear(256, 2)
        self.gem = nn.Linear(768, 2, bias=False)
        self.strips = projection(4 * 768, 128)
        self.heading = nn.Linear(384, 2)
        self.zones = nn.Linear(1024, len(zones))
        self.offset = nn.Sequential(nn.Linear(1024 + len(zones), 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 2))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, features):
        cls, strips, gem = features.float().split((768, 4 * 768, 768), dim=-1)
        shared = self.shared(cls)
        context = torch.cat((shared, gem), dim=-1)
        zones = self.zones(context)
        position = self.location(shared) + self.gem(gem) + self.offset(torch.cat((context, zones.softmax(dim=-1)), dim=-1))
        heading = self.heading(torch.cat((shared, self.strips(strips)), dim=-1))
        return {"position": position, "heading": heading, "zone_logits": zones}



GPS_FRAME = {'latitude': 39.951683949071864,
 'longitude': -75.19180419884495,
 'scale_m': 70.56783546574682}
LOOKUP = {'database_splits': ['training', 'validation'],
 'heading_bins': 36,
 'heading_bonus': 0.03,
 'k': 10,
 'pca_width': 512,
 'references': 6507,
 'retrieval_weight': 0.9,
 'temperature': 0.01,
 'video_references': 4871,
 'zone_width': 0.5668304792969843,
 'zones': 31}


"""Append these definitions to the native ViT-B/14, SALAD, GPS-frame and SALAD-head sources.

One frozen backbone (DINOv2 ViT-B/14 with the published SALAD aggregation) feeds three small parts:
  * k-NN lookup (v4 design): cosine similarity between PCA-reduced SALAD descriptors of the query and of every
    labelled reference image, minus a handicap for video frames, plus a bonus when the reference faces the way
    the heading network predicts. The softmax(similarity / T)-weighted mean of the top-k reference positions
    is the lookup position.
  * GPS regression: main's SALAD heads (zone classifier + offset) on pooled ViT-B tokens.
  * heading network: 36 ten-degree bins on the same pooled tokens.
Final position = w * lookup + (1 - w) * regression, in the training GPS frame.
"""


class HeadingNetwork(nn.Module):
    def __init__(self, width, bins):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 512), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(512, bins))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("std", torch.ones(width))
        self.register_buffer("bins", torch.zeros(bins, 2))

    def forward(self, pooled):
        return self.net((pooled - self.mean) / self.std).softmax(dim=1) @ self.bins


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gps_frame = GPSFrame(**GPS_FRAME)
        self.backbone = TorchDinov2(SALAD_CONFIG)
        self.aggregation = SaladAggregation()
        self.heads = SaladHeads(torch.zeros(LOOKUP["zones"], 2, dtype=torch.long), LOOKUP["zone_width"])
        self.heading = HeadingNetwork(6 * 768, LOOKUP["heading_bins"])
        size, width = LOOKUP["references"], LOOKUP["pca_width"]
        # Reference descriptors and the PCA basis are stored in float16 to keep model.pt small.
        self.register_buffer("pca_centre", torch.zeros(8448))
        self.register_buffer("pca_basis", torch.zeros(8448, width, dtype=torch.float16))
        self.register_buffer("reference_descriptors", torch.zeros(size, width, dtype=torch.float16))
        self.register_buffer("reference_positions", torch.zeros(size, 2, dtype=torch.float64))
        self.register_buffer("reference_headings", torch.zeros(size, 2))
        self.register_buffer("reference_offsets", torch.zeros(size))
        self.eval()

    def features(self, images):
        tokens = self.backbone(pixel_values=images).last_hidden_state
        cls = tokens[:, 0]
        patches = tokens[:, 1:].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
        # The references were cached in float16; round the query the same way.
        descriptor = F.normalize(self.aggregation(patches, cls).half().float(), dim=1)
        strips = F.adaptive_avg_pool2d(patches, (1, 4)).flatten(1)
        gem = F.layer_norm(F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3), (768,))
        pooled = torch.cat((cls, strips, gem), dim=1).half().float()
        return descriptor, pooled

    def lookup(self, descriptor, heading):
        query = F.normalize((descriptor - self.pca_centre) @ self.pca_basis.float(), dim=1)
        similarity = query @ self.reference_descriptors.float().T + self.reference_offsets
        similarity = similarity + LOOKUP["heading_bonus"] * (heading @ self.reference_headings.T)
        top, index = similarity.double().topk(LOOKUP["k"], dim=1)
        weights = torch.softmax(top / LOOKUP["temperature"], dim=1)
        return (weights.unsqueeze(-1) * self.reference_positions[index]).sum(dim=1)

    @torch.inference_mode()
    def predict_positions(self, images):
        descriptor, pooled = self.features(images)
        regression = self.heads(pooled)["position"].double()
        looked_up = self.lookup(descriptor, self.heading(pooled))
        return regression.lerp(looked_up, LOOKUP["retrieval_weight"])

    @torch.inference_mode()
    def predict(self, batch):
        if not isinstance(batch, torch.Tensor):
            batch = torch.stack(list(batch))
        if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected (N, 3, 224, 224), got {tuple(batch.shape)}")
        self.eval()
        # The course loader skips tensors it cannot match, so refuse to run without the lookup tables.
        if not (self.reference_descriptors.abs().sum() > 0 and self.pca_basis.abs().sum() > 0
                and self.heading.bins.abs().sum() > 0 and self.heads.zone_cells.abs().sum() > 0):
            raise ValueError("The lookup tables were not loaded from model.pt.")
        if int((self.reference_offsets != 0).sum()) != LOOKUP["video_references"]:
            raise ValueError("The video-frame handicaps were not loaded from model.pt.")
        positions = torch.cat([self.predict_positions(images) for images in batch.cpu().float().split(16)])
        if not torch.isfinite(positions).all():
            raise ValueError("The model produced non-finite coordinates.")
        return [list(self.gps_frame.decode(position)) for position in positions.tolist()]


def get_model():
    return Model()
