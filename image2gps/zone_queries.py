"""Location hypotheses decoded from pooled features or image patches."""

import torch
from torch import nn
from torch.nn import functional as F


ZONE_HEADS = ("shared-offset", "pooled-zone-offsets", "spatial-zone-offsets")


def geographic_targets(positions, centers, width, sigma):
    offsets = positions[:, None] - centers
    logits = -offsets.square().sum(dim=-1) / (2 * sigma ** 2)
    # Supervise offsets only for zones close enough to predict this position.
    in_range = offsets.abs().amax(dim=-1) <= width
    in_range.scatter_(1, logits.argmax(dim=1, keepdim=True), True)
    return logits.masked_fill(~in_range, -torch.inf).softmax(dim=1)


def local_zone_position(logits, positions, neighbors):
    nearby = neighbors[logits.argmax(dim=1)]
    weights = logits.masked_fill(~nearby, -torch.inf).softmax(dim=1)
    return (weights[:, :, None] * positions).sum(dim=1)


class ZoneQueryHeads(nn.Module):
    """Give each zone a shared decoder and, optionally, a query over the patch grid."""

    def __init__(self, hidden_size, cells, width, mode, patch_side=4):
        super().__init__()
        if mode not in ZONE_HEADS:
            raise ValueError(f"Unknown zone head: {mode}")
        self.mode, self.hidden_size, self.width = mode, hidden_size, width
        self.patch_side = patch_side
        dimension = 96
        centers = (cells.float() + 0.5) * width
        self.register_buffer("centers", centers)
        self.register_buffer("neighbors", (cells[:, None] - cells).abs().amax(dim=-1) <= 1)
        axis = (torch.arange(patch_side).float() + 0.5) * (2 / patch_side) - 1
        self.register_buffer("pixel_xy", torch.cartesian_prod(axis, axis).flip(-1))
        self.scene = nn.Sequential(nn.Linear(2 * hidden_size, dimension), nn.LayerNorm(dimension),
                                   nn.GELU(), nn.Dropout(0.15))
        self.patches = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dimension))
        self.patch_position = nn.Linear(2, dimension)
        self.heading_query = nn.Linear(dimension, dimension)
        self.heading_attention = nn.MultiheadAttention(dimension, 4, batch_first=True)
        self.heading = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 2))
        if mode == "shared-offset":
            self.zone_logits = nn.Linear(dimension, len(cells))
            self.position = nn.Sequential(nn.Linear(dimension + len(cells), dimension), nn.LayerNorm(dimension),
                                          nn.GELU(), nn.Linear(dimension, 2))
        else:
            self.zone_embeddings = nn.Parameter(torch.randn(len(cells), dimension) * 0.02)
            self.scene_to_query = nn.Linear(dimension, dimension)
            self.zone_coordinates = nn.Linear(2, dimension, bias=False)
            if mode == "spatial-zone-offsets":
                self.zone_attention = nn.MultiheadAttention(dimension, 4, batch_first=True)
            self.expert = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, dimension),
                                        nn.GELU(), nn.Linear(dimension, 3))

    def forward(self, embeddings):
        hidden = self.hidden_size
        scene = self.scene(torch.cat((embeddings[:, :hidden], embeddings[:, 5 * hidden:6 * hidden]), dim=1))
        raw = embeddings[:, 6 * hidden:].reshape(len(embeddings), self.patch_side ** 2, hidden)
        patches = self.patches(raw) + self.patch_position(self.pixel_xy)
        attention, _ = self.heading_attention(self.heading_query(scene)[:, None], patches, patches, need_weights=False)
        heading = self.heading(attention[:, 0] + scene)
        if self.mode == "shared-offset":
            logits = self.zone_logits(scene)
            location = self.position(torch.cat((scene, logits.softmax(dim=1)), dim=1))
            return {"logits": logits, "position": location, "heading": heading}
        queries = self.scene_to_query(scene)[:, None] + self.zone_embeddings + self.zone_coordinates(self.centers)
        if self.mode == "spatial-zone-offsets":
            attention, _ = self.zone_attention(queries, patches, patches, need_weights=False)
            queries = queries + attention
        output = self.expert(queries)
        logits = output[..., 0]
        positions = self.centers + self.width * output[..., 1:].tanh()
        return {"logits": logits, "position": local_zone_position(logits, positions, self.neighbors),
                "heading": heading, "per_zone_positions": positions}


def zone_query_loss(prediction, positions, headings, targets):
    if "per_zone_positions" in prediction:
        candidates = prediction["per_zone_positions"]
        errors = F.smooth_l1_loss(candidates, positions[:, None].expand_as(candidates), reduction="none").mean(dim=-1)
        gps = (errors * targets).sum(dim=1).mean()
    else:
        gps = F.smooth_l1_loss(prediction["position"], positions)
    zone = -(prediction["logits"].log_softmax(dim=1) * targets).sum(dim=1).mean()
    heading = F.mse_loss(prediction["heading"], headings)
    return gps + 0.25 * zone + 0.05 * heading
