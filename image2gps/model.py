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


class SpatialDinov2ImageGPSModel(Dinov2ImageGPSModel):
    """Add a local GPS correction from a query over 16 DINO patch regions."""

    def __init__(self, *, spatial_attention, **kwargs):
        super().__init__(**kwargs)
        if spatial_attention not in ("visual", "heading") or self.pooling != "gem-strips":
            raise ValueError("Spatial attention needs visual or heading mode with GeM and strips")
        if self.zone_grid is None or self.zone_mode != "soft":
            raise ValueError("The spatial GPS correction requires a soft zone grid")
        self.spatial_attention_mode = spatial_attention
        self.spatial_base_width = 6 * self.hidden_size
        self.embedding_width = self.spatial_base_width + 16 * self.hidden_size
        with torch.random.fork_rng(devices=[]):
            self.spatial_attention = nn.ModuleDict({
                "patch": nn.Linear(self.hidden_size, 128),
                "query": nn.Linear(self.hidden_size, 128),
                "yaw": nn.Linear(2, 128, bias=False),
                "attention": nn.MultiheadAttention(128, 4, batch_first=True),
                "output": nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 2)),
            })
            self.spatial_attention["coordinates"] = nn.Embedding(16, 128)
            nn.init.normal_(self.spatial_attention["coordinates"].weight, std=0.02)
        nn.init.zeros_(self.spatial_attention["output"][-1].weight)
        nn.init.zeros_(self.spatial_attention["output"][-1].bias)

    @torch.no_grad()
    def encode(self, images):
        tokens = self.backbone(pixel_values=images).last_hidden_state
        patch = self.backbone.config.patch_size
        rows, columns = images.shape[-2] // patch, images.shape[-1] // patch
        patches = tokens[:, 1:].reshape(len(images), rows, columns, self.hidden_size).permute(0, 3, 1, 2)
        spatial = patches.contiguous() if self.contiguous_pooling else patches
        strips = F.adaptive_avg_pool2d(spatial, (1, 4)).flatten(1)
        gem = F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3)
        gem = F.layer_norm(gem, (self.hidden_size,))
        regions = F.adaptive_avg_pool2d(spatial, (4, 4)).flatten(2).transpose(1, 2).flatten(1)
        return torch.cat((tokens[:, 0], strips, gem, regions), dim=1)

    def predict_embeddings(self, embeddings, *, include_heading=True):
        with_yaw = self.spatial_attention_mode == "heading"
        outputs = super().predict_embeddings(
            embeddings[:, :self.spatial_base_width], include_heading=include_heading or with_yaw,
        )
        layers = self.spatial_attention
        regions = embeddings[:, self.spatial_base_width:].reshape(len(embeddings), 16, self.hidden_size)
        regions = layers["patch"](regions) + layers["coordinates"].weight
        query = layers["query"](embeddings[:, :self.hidden_size])
        # The GPS loss can train the query, while yaw itself remains supervised by heading labels.
        yaw = (F.normalize(outputs["heading"].detach(), dim=1) if with_yaw
               else query.new_zeros((len(query), 2)))
        query = (query + layers["yaw"](yaw)).unsqueeze(1)
        pooled, _ = layers["attention"](query, regions, regions, need_weights=False)
        outputs["position"] = outputs["position"] + layers["output"](pooled.squeeze(1))
        if with_yaw and not include_heading:
            del outputs["heading"]
        return outputs


class PatchFeatureDinov2ImageGPSModel(Dinov2ImageGPSModel):
    """Expose the cached 4×4 grid while retaining the original trained heads."""

    encode = SpatialDinov2ImageGPSModel.encode

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.pooling != "gem-strips":
            raise ValueError("Patch retrieval requires GeM and strip features")
        self.spatial_base_width = 6 * self.hidden_size
        self.embedding_width = self.spatial_base_width + 16 * self.hidden_size

    def predict_embeddings(self, embeddings, *, include_heading=True):
        return super().predict_embeddings(embeddings[:, :self.spatial_base_width], include_heading=include_heading)


def make_dinov2_model(*, spatial_attention="none", patch_features=False, **kwargs):
    if patch_features:
        return PatchFeatureDinov2ImageGPSModel(**kwargs)
    if spatial_attention == "none":
        return Dinov2ImageGPSModel(**kwargs)
    return SpatialDinov2ImageGPSModel(spatial_attention=spatial_attention, **kwargs)
