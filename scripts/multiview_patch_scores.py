"""Score reference images from distinct compass bins within each candidate anchor."""

import torch

from image2gps.retrieval import patch_similarity


def select_views(scores, anchors, image_anchors, image_bins, count):
    eligible = anchors.unsqueeze(-1) == image_anchors
    references, available = [], []
    for _ in range(count):
        best, indices = scores[:, None, :].masked_fill(~eligible, -torch.inf).max(dim=-1)
        references.append(indices)
        available.append(best.isfinite())
        eligible = eligible & (image_bins[indices].unsqueeze(-1) != image_bins)
    return torch.stack(references, dim=-1), torch.stack(available, dim=-1)


def multiview_patch_scores(query_patches, gallery_patches, image_similarity, heading_agreement,
                           anchors, image_anchors, image_bins, incumbent_refs, heading_weight, patch_weight):
    visual_heading = image_similarity + heading_weight * heading_agreement
    counts = (2, 3)
    results = {f"{count}-views-{mode}": [] for count in counts for mode in ("patch", "visual", "yaw")}
    for start in range(0, len(query_patches), 32):
        batch = slice(start, start + 32)
        query = query_patches[batch]
        refs, available = select_views(visual_heading[batch], anchors[batch], image_anchors, image_bins, max(counts))
        if not torch.equal(refs[..., 0], incumbent_refs[batch]):
            raise ValueError("First reference differs from the deployed reference")
        local = patch_weight * patch_similarity(query, gallery_patches[refs.flatten(1, 2)]).reshape_as(refs)
        local = local.masked_fill(~available, -torch.inf)
        batch_ids = torch.arange(len(query), device=refs.device)[:, None, None]
        visual = image_similarity[batch][batch_ids, refs]
        joint = visual_heading[batch][batch_ids, refs]
        # Use the same reference set for each control. Relative scores keep the
        # incumbent patch contribution exactly when only one view is available.
        for mode, evidence in (("patch", local), ("visual", local + (visual - visual[..., :1])),
                               ("yaw", local + (joint - joint[..., :1]))):
            for count in counts:
                results[f"{count}-views-{mode}"].append(evidence[..., :count].amax(dim=-1))
    return {name: torch.cat(batches) for name, batches in results.items()}
