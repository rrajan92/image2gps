"""Directional place retrieval with a spatial agreement gate."""

import torch
from torch import nn
from torch.nn import functional as F


def descriptor(embeddings, hidden_size):
    cls = F.normalize(embeddings[:, :hidden_size], dim=1)
    gem = F.normalize(embeddings[:, 5 * hidden_size:6 * hidden_size], dim=1)
    return F.normalize(torch.cat((cls, gem), dim=1), dim=1)


def best_view_per_anchor(scores, anchor_ids, count):
    result = scores.new_full((len(scores), count), -torch.inf)
    return result.scatter_reduce_(1, anchor_ids.expand(len(scores), -1), scores, reduce="amax")


def visual_candidates(embeddings, hidden_size, bank, candidates, image_bank=None):
    anchor_ids, locations, prototypes, _ = bank
    query = descriptor(embeddings, hidden_size)
    similarity = query @ prototypes.T
    visual_scores = best_view_per_anchor(similarity, anchor_ids, len(locations))
    shortlist_scores = visual_scores
    if image_bank is not None:
        image_anchor_ids, image_descriptors = image_bank
        shortlist_scores = best_view_per_anchor(query @ image_descriptors.T, image_anchor_ids, len(locations))
    ids = shortlist_scores.topk(min(candidates, len(locations)), dim=1).indices
    visual_top = visual_scores.gather(1, ids)
    return similarity, visual_top, ids, locations[ids]


def heading_scores(similarity, query_headings, bank, candidates, strength):
    anchor_ids, locations, _, ref_headings = bank
    agreement = query_headings @ ref_headings.T
    return best_view_per_anchor(
        similarity + strength * agreement, anchor_ids, len(locations),
    ).gather(1, candidates)


def weighted_position(scores, positions, temperature):
    weights = (scores / temperature).softmax(dim=1)
    center = (weights.unsqueeze(2) * positions).sum(dim=1)
    return center, weights


def candidate_spread_m(positions, center, weights, scale_m):
    return ((positions - center[:, None]).square().sum(dim=2) * weights).sum(dim=1).sqrt() * scale_m


def visual_confidence(best_score):
    return ((best_score - 0.35) / 0.25).clamp(0, 1)


def blend_positions(baseline, retrieval, confidence, spread, radius_m, max_weight):
    weight = max_weight * confidence * (1 - spread / radius_m).clamp(0, 1)
    return baseline.lerp(retrieval, weight[:, None]), weight


def patch_similarity(query, references):
    """Average the strongest eight local matches in each image-to-image direction."""
    axis = torch.arange(4, dtype=query.dtype, device=query.device)
    grid = torch.cartesian_prod(axis, axis)
    displacement = torch.cdist(grid, grid, p=1)
    local = torch.einsum("bpd,bkrd->bkpr", query, references) - 0.025 * displacement
    strongest_query = local.amax(dim=3).topk(8, dim=2).values.mean(dim=2)
    strongest_reference = local.amax(dim=2).topk(8, dim=2).values.mean(dim=2)
    return (strongest_query + strongest_reference) / 2


def patch_reference_ids(query, heading, candidates, image_ids, image_descriptors, image_headings, heading_weight):
    scores = query @ image_descriptors.T + heading_weight * (heading @ image_headings.T)
    eligible = candidates[:, :, None] == image_ids[None, None, :]
    return scores[:, None, :].masked_fill(~eligible, -torch.inf).argmax(dim=2)


class HeadingRetrieval(nn.Module):
    def __init__(self, *, anchors, prototypes, hidden_size, scale_m, candidates, temperature,
                 heading_weight, radius_m, max_weight, images=0, patch_weight=0):
        super().__init__()
        self.hidden_size = hidden_size
        self.scale_m = scale_m
        self.candidates = candidates
        self.temperature = temperature
        self.heading_weight = heading_weight
        self.radius_m = radius_m
        self.max_weight = max_weight
        self.patch_weight = patch_weight
        self.register_buffer("anchor_ids", torch.zeros(prototypes, dtype=torch.long))
        self.register_buffer("locations", torch.zeros(anchors, 2, dtype=torch.float64))
        self.register_buffer("prototypes", torch.zeros(prototypes, 2 * hidden_size, dtype=torch.float32))
        self.register_buffer("reference_headings", torch.zeros(prototypes, 2, dtype=torch.float32))
        if images:
            self.register_buffer("image_anchor_ids", torch.zeros(images, dtype=torch.long))
            self.register_buffer("image_descriptors", torch.zeros(images, 2 * hidden_size, dtype=torch.float32))
        else:
            self.register_buffer("image_anchor_ids", None)
            self.register_buffer("image_descriptors", None)
        if patch_weight:
            if not images:
                raise ValueError("Patch reranking requires reference images")
            self.register_buffer("image_headings", torch.zeros(images, 2, dtype=torch.float32))
            self.register_buffer("image_patches", torch.zeros(images, 16, hidden_size, dtype=torch.float32))

    def forward(self, embeddings, heads):
        bank = (self.anchor_ids, self.locations, self.prototypes, self.reference_headings)
        image_bank = None
        if self.image_anchor_ids is not None and not self.patch_weight:
            image_bank = (self.image_anchor_ids, self.image_descriptors)
        similarity, visual_top, candidates, candidate_locations = visual_candidates(
            embeddings, self.hidden_size, bank, self.candidates, image_bank,
        )
        heading = F.normalize(heads["heading"], dim=1)
        scores = heading_scores(similarity, heading, bank, candidates, self.heading_weight)
        center, weights = weighted_position(scores, candidate_locations, self.temperature)
        spread = candidate_spread_m(candidate_locations, center, weights, self.scale_m)
        if self.patch_weight:
            references = patch_reference_ids(
                descriptor(embeddings, self.hidden_size), heading, candidates, self.image_anchor_ids,
                self.image_descriptors, self.image_headings, self.heading_weight,
            )
            regions = embeddings[:, 6 * self.hidden_size:].reshape(len(embeddings), 16, self.hidden_size)
            patches = patch_similarity(F.normalize(regions, dim=2), self.image_patches[references])
            # Preserve the incumbent spread and gate weight while reranking the locations.
            center, _ = weighted_position(scores + self.patch_weight * patches, candidate_locations, self.temperature)
        return blend_positions(
            heads["position"].double(), center, visual_confidence(visual_top.amax(dim=1)),
            spread, self.radius_m, self.max_weight,
        )
