"""Training grid and losses for the coarse-to-fine GPS head."""

import torch
from torch.nn import functional as F


def make_zone_grid(samples, gps_frame, size_m, *, mode="hard"):
    width = size_m / gps_frame.scale_m
    positions = torch.tensor([gps_frame.encode(sample.gps) for sample in samples], dtype=torch.float32)
    cells = torch.floor(positions / width).to(torch.long).unique(dim=0).tolist()
    return {"width": width, "cells": sorted(cells), "size_m": size_m, "mode": mode}


def zone_targets(positions, cells, width):
    coordinates = torch.floor(positions / width).to(torch.long)
    matches = (coordinates[:, None, :] == cells).all(dim=2)
    covered = matches.any(dim=1)
    indices = matches.to(torch.int32).argmax(dim=1)
    return indices, covered


def zone_loss(model, outputs, targets, indices, covered, weight, *, training):
    if training and model.zone_mode == "hard":
        # Fit the local offset relative to the observed cell during training.
        local_prediction = model.zone_centers[indices] + outputs["zone_offset"]
        regression = F.smooth_l1_loss(local_prediction, targets)
    else:
        regression = F.smooth_l1_loss(outputs["position"], targets)
    if not weight:
        return regression
    classification = F.cross_entropy(outputs["zone_logits"], indices, reduction="none")
    classification = (classification * covered).sum() / covered.sum().clamp_min(1)
    return regression + weight * classification
