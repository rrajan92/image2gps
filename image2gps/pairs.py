"""Construct and train on opposite-facing photographs of the same capture point."""

from collections import defaultdict
from itertools import combinations
import math
from pathlib import PurePosixPath
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate

from .data import distance_m


MIN_HEADING_SEPARATION = 150
MAX_CAPTURE_DISTANCE_M = 1.0


def opposite_view_pairs(samples):
    """Yield eligible sample indices, most nearly opposite first within each attempt."""
    attempts = defaultdict(list)
    for index, sample in enumerate(samples):
        if sample.heading is not None and PurePosixPath(sample.recording).name.startswith("attempt_"):
            attempts[sample.recording].append((index, sample))
    threshold = math.cos(math.radians(MIN_HEADING_SEPARATION))
    for attempt in attempts.values():
        candidates = []
        for (i, a), (j, b) in combinations(attempt, 2):
            cosine = math.fsum(x * y for x, y in zip(a.heading, b.heading))
            if cosine <= threshold and distance_m(a.gps, b.gps) <= MAX_CAPTURE_DISTANCE_M:
                candidates.append((cosine, i, j))
        for _, i, j in sorted(candidates):
            yield i, j


class OppositeViewBatchSampler:
    def __init__(self, samples, batch_size, seed):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("Paired batches require an even batch size of at least two")
        self.pairs = []
        selected = set()
        for a, b in opposite_view_pairs(samples):
            if a not in selected and b not in selected:
                self.pairs.append((a, b))
                selected.update((a, b))
        if not self.pairs:
            raise ValueError("No eligible opposite-facing photo pairs in the training fold")
        self.singles = [index for index in range(len(samples)) if index not in selected]
        self.batch_size = batch_size
        self.size = len(samples)
        self.random = random.Random(seed)

    def __iter__(self):
        singles = self.singles.copy()
        self.random.shuffle(singles)
        # Shuffle two-image units so a pair stays together and every image is used once.
        units = self.pairs + [singles[start:start + 2] for start in range(0, len(singles), 2)]
        self.random.shuffle(units)
        per_batch = self.batch_size // 2
        for start in range(0, len(units), per_batch):
            yield [index for unit in units[start:start + per_batch] for index in unit]

    def __len__(self):
        return math.ceil(self.size / self.batch_size)


class PairCollator:
    def __init__(self, pairs, samples):
        self.partners = {samples[a].name: samples[b].name for a, b in pairs}

    def __call__(self, rows):
        batch = default_collate(rows)
        index = {name: i for i, name in enumerate(batch["name"])}
        pairs = [
            (i, index[partner]) for name, i in index.items()
            if (partner := self.partners.get(name)) in index
        ]
        batch["pair_indices"] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
        return batch


def paired_batches(loader, samples, args):
    sampler = OppositeViewBatchSampler(samples, args.batch_size, args.seed)
    print(f"Paired {2 * len(sampler.pairs)} training photos across {len(sampler.pairs)} opposite-facing pairs", flush=True)
    return DataLoader(
        loader.dataset, batch_sampler=sampler, collate_fn=PairCollator(sampler.pairs, samples),
        num_workers=loader.num_workers, persistent_workers=loader.persistent_workers,
        pin_memory=loader.pin_memory, generator=loader.generator,
    )


def pair_consistency(positions, pairs):
    if not pairs.numel():
        return positions.new_zeros(())
    first, second = pairs.to(positions.device).unbind(dim=1)
    # Each pair contributes in proportion to its two images in the batch.
    return F.smooth_l1_loss(positions[first], positions[second], reduction="sum") / len(positions)
