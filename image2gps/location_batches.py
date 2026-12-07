"""Mix sampling cells within batches and optionally thin repeated video views."""

from collections import defaultdict
import math
import random

from torch.utils.data import DataLoader


def repeated_video_views(samples, gps_frame, cap):
    """Group video views into 2 m cells and 30° heading bins within each recording."""
    groups = defaultdict(list)
    width = 2.0 / gps_frame.scale_m
    for index, sample in enumerate(samples):
        if sample.is_video_frame and sample.heading is not None:
            cell = tuple(math.floor(axis / width) for axis in gps_frame.encode(sample.gps))
            heading = round(math.degrees(math.atan2(*sample.heading)) / 30) % 12
            groups[sample.recording, cell, heading].append(index)
    return [indices for indices in groups.values() if len(indices) > cap]


class InterleavedLocationBatchSampler:
    def __init__(self, samples, gps_frame, cell_size_m, batch_size, seed, video_view_cap=None, *,
                 balance_exponent=None):
        width = cell_size_m / gps_frame.scale_m
        cells = defaultdict(list)
        for index, sample in enumerate(samples):
            cell = tuple(math.floor(axis / width) for axis in gps_frame.encode(sample.gps))
            cells[cell].append(index)
        self.cells = list(cells.values())
        self.video_view_cap = video_view_cap
        self.repeated_views = [] if video_view_cap is None else repeated_video_views(samples, gps_frame, video_view_cap)
        self.size = len(samples) - sum(len(indices) - video_view_cap for indices in self.repeated_views)
        self.batch_size = batch_size
        self.random = random.Random(seed)
        self.thinning_random = random.Random(seed)
        self.cell_draws = None
        if balance_exponent is not None:
            weights = [len(cell) ** balance_exponent for cell in self.cells]
            total = sum(weights)
            targets = [self.size * weight / total for weight in weights]
            self.cell_draws = [int(target) for target in targets]
            # Round down first, then allocate remaining draws to the largest remainders.
            by_remainder = sorted(range(len(targets)), key=lambda i: self.cell_draws[i] - targets[i])
            for i in by_remainder[:self.size - sum(self.cell_draws)]:
                self.cell_draws[i] += 1
            self.remaining = [[] for _ in self.cells]

    def draw_from_cell(self, index):
        drawn = []
        remaining = self.remaining[index]
        count = self.cell_draws[index]
        while len(drawn) < count:
            if not remaining:
                remaining.extend(self.cells[index])
                self.random.shuffle(remaining)
            take = min(count - len(drawn), len(remaining))
            drawn.extend(remaining[-take:])
            del remaining[-take:]
        return drawn

    def __iter__(self):
        excluded = {
            index for group in self.repeated_views
            for index in self.thinning_random.sample(group, len(group) - self.video_view_cap)
        }
        scheduled = []
        for cell_index, cell in enumerate(self.cells):
            if self.cell_draws is None:
                indices = [index for index in cell if index not in excluded]
                self.random.shuffle(indices)
            else:
                indices = self.draw_from_cell(cell_index)
            phase = self.random.random()
            # Spread each cell's draws evenly over the epoch.
            scheduled.extend(((slot + phase) / len(indices), index) for slot, index in enumerate(indices))
        order = [index for _, index in sorted(scheduled)]
        for start in range(0, len(order), self.batch_size):
            yield order[start:start + self.batch_size]

    def __len__(self):
        return math.ceil(self.size / self.batch_size)


def location_batches(loader, samples, gps_frame, args):
    sampler = InterleavedLocationBatchSampler(
        samples, gps_frame, args.batch_grid_size_m, args.batch_size, args.training_seed, args.video_view_cap,
        balance_exponent=args.location_balance_exponent,
    )
    print(f"Interleaving {sampler.size} training draws across {len(sampler.cells)} "
          f"{args.batch_grid_size_m:g} m cells", flush=True)
    if args.location_balance_exponent is not None:
        print(f"Allocating draws in proportion to cell image count^{args.location_balance_exponent:g}", flush=True)
    if args.video_view_cap is not None:
        print(f"Thinning {len(samples) - sampler.size} repeated video frames per epoch "
              f"across {len(sampler.repeated_views)} capped groups", flush=True)
    return DataLoader(
        loader.dataset, batch_sampler=sampler, collate_fn=loader.collate_fn,
        num_workers=loader.num_workers, persistent_workers=loader.persistent_workers,
        pin_memory=loader.pin_memory, generator=loader.generator,
    )
