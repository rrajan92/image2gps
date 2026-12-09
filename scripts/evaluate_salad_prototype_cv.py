"""Leave-one-photo-round-out evaluation of SALAD prototype grouping."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.nn.functional import normalize

from image2gps.data import EARTH_RADIUS_M, GPSFrame, distance_m, read_manifest, split_training
from image2gps.retrieval import best_view_per_anchor, weighted_position
from scripts.run_heading_retrieval import error_summary, group_training_views
from scripts.run_salad_retrieval import load_salad_features
from scripts.run_zone_query_ablation import save_csv


REGIMES = ("known-spots", "new-point", "video-only-nearby")
SEEDS = {"heading-bins": (5190,), "one-per-cell": (5190,), "appearance": (5190, 5191, 5192),
         "random-groups": (5190, 5191, 5192)}


def spherical_centers(features, initial):
    centers = initial
    for _ in range(15):
        assigned = (features @ centers.T).argmax(dim=1)
        counts = torch.bincount(assigned, minlength=len(centers))
        sums = torch.zeros_like(centers).index_add_(0, assigned, features)
        centers = torch.where(counts[:, None] > 0, normalize(sums, dim=1), centers)
    return centers


class FoldGallery:
    """Recompute every affected anchor after a query-specific photo exclusion."""

    def __init__(self, samples, descriptors, frame):
        self.descriptors = descriptors
        self.positions, self.members, groups = group_training_views(samples, frame, 10, 8)
        self.headings = torch.empty(len(samples), dtype=torch.long)
        self.anchors = torch.empty(len(samples), dtype=torch.long)
        for (anchor, heading), rows in groups.items():
            self.headings[rows] = heading
            self.anchors[rows] = anchor
        self.cached_anchor = lru_cache(maxsize=None)(self.anchor)

    def anchor(self, anchor, excluded, variant, seed):
        reference = torch.tensor([i for i in self.members[anchor] if i not in excluded], dtype=torch.long)
        if not len(reference):
            return None
        vectors = self.descriptors[reference]
        location = self.positions[reference].mean(dim=0)
        if variant == "one-per-cell":
            prototypes = vectors.mean(dim=0, keepdim=True)
        else:
            headings = self.headings[reference]
            bins, sizes = headings.unique(return_counts=True)
            if variant == "heading-bins":
                prototypes = torch.stack([vectors[headings == direction].mean(dim=0) for direction in bins])
            else:
                rng = torch.Generator().manual_seed(seed + 104729 * anchor)
                shuffled = vectors[torch.randperm(len(vectors), generator=rng)]
                if variant == "random-groups":
                    prototypes = torch.stack([group.mean(dim=0) for group in shuffled.split(sizes.tolist())])
                else:
                    prototypes = spherical_centers(vectors, shuffled[:len(bins)].clone())
        return normalize(prototypes, dim=1), location

    def predict(self, queries, excluded_by_anchor, variant, seed):
        mapping, locations, prototypes = [], [], []
        for anchor in self.members:
            excluded = excluded_by_anchor.get(anchor, frozenset())
            result = self.cached_anchor(anchor, excluded, variant, seed)
            if result is None:
                continue
            centers, location = result
            mapping.extend([len(locations)] * len(centers))
            locations.append(location)
            prototypes.append(centers)
        if len(locations) < 5:
            raise ValueError("Fewer than five eligible anchors in this gallery")
        locations = torch.stack(locations)
        scores = queries @ torch.cat(prototypes).T
        best = best_view_per_anchor(scores, torch.tensor(mapping), len(locations)).topk(5, dim=1)
        return weighted_position(best.values, locations[best.indices], 0.035)[0], len(mapping)


def nearby_stills(gps, positions, radius=25):
    lat, lon = np.radians(gps)
    latitudes, longitudes = positions.T
    h = np.sin((latitudes - lat) / 2) ** 2 + np.cos(lat) * np.cos(latitudes) * np.sin((longitudes - lon) / 2) ** 2
    return np.flatnonzero(h <= np.sin(radius / (2 * EARTH_RADIUS_M)) ** 2)


def gallery_exclusions(references, queries):
    by_station = defaultdict(list)
    photos = [i for i, sample in enumerate(references) if not sample.is_video_frame]
    for index in photos:
        by_station[references[index].split_group].append(index)
    photo_positions = np.radians(np.array([references[i].gps for i in photos]))
    groups = defaultdict(list)
    for index, sample in enumerate(queries):
        groups["known-spots", ()].append(index)
        groups["new-point", tuple(by_station[sample.split_group])].append(index)
        nearby = nearby_stills(sample.gps, photo_positions)
        groups["video-only-nearby", tuple(photos[i] for i in nearby)].append(index)
    return groups


def score_fold(name, references, queries, reference_features, query_features):
    frame = GPSFrame.fit(references)
    bank = FoldGallery(references, reference_features, frame)
    groups = gallery_exclusions(references, queries)
    rows = []
    for (regime, excluded), indices in groups.items():
        excluded_by_anchor = defaultdict(set)
        for index in excluded:
            if references[index].is_video_frame:
                raise ValueError("Video frames must remain available in all regimes")
            excluded_by_anchor[int(bank.anchors[index])].add(index)
        keys = {anchor: frozenset(values) for anchor, values in excluded_by_anchor.items()}
        for variant, seeds in SEEDS.items():
            for seed in seeds:
                predicted, count = bank.predict(query_features[indices], keys, variant, seed)
                for index, point in zip(indices, predicted.tolist()):
                    sample = queries[index]
                    prediction = frame.decode(point)
                    rows.append({
                        "round": name, "regime": regime, "variant": variant, "seed": seed, "attempt": sample.recording,
                        "image": sample.name, "excluded_photos": len(excluded), "prototype_count": count,
                        "predicted_latitude": prediction[0], "predicted_longitude": prediction[1],
                        "latitude": sample.gps[0], "longitude": sample.gps[1], "error_m": distance_m(prediction, sample.gps),
                    })
    if len(rows) != len(queries) * len(REGIMES) * sum(map(len, SEEDS.values())):
        raise ValueError(f"Incomplete evaluation for {name}")
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    per_seed = []
    for row in rows:
        for round_name in ("pooled", row["round"]):
            groups[round_name, row["regime"], row["variant"], row["seed"]].append(row["error_m"])
    for (round_name, regime, variant, seed), errors in sorted(groups.items()):
        per_seed.append({"round": round_name, "regime": regime, "variant": variant, "seed": seed,
                         **error_summary(errors), "within_10m": fmean(e <= 10 for e in errors),
                         "within_25m": fmean(e <= 25 for e in errors)})
    pooled = defaultdict(list)
    for row in per_seed:
        pooled[row["round"], row["regime"], row["variant"]].append(row)
    metrics = ("mean", "p50", "p90", "within_10m", "within_25m")
    return per_seed, [
        {"round": group[0], "regime": group[1], "variant": group[2], "count": results[0]["count"],
         "seeds": len(results), **{key: fmean(row[key] for row in results) for key in metrics}}
        for group, results in sorted(pooled.items())
    ]


def paired_intervals(rows):
    errors = defaultdict(list)
    attempts = {}
    for row in rows:
        errors[row["regime"], row["variant"], row["image"]].append(row["error_m"])
        attempts[row["image"]] = row["attempt"]
    attempt_groups = defaultdict(list)
    for image, attempt in attempts.items():
        attempt_groups[attempt].append(image)
    groups = list(attempt_groups.values())
    counts = np.array([len(group) for group in groups])
    bootstrap = np.random.default_rng(5190).integers(len(groups), size=(10000, len(groups)))
    draws = counts[bootstrap].sum(axis=1)
    comparisons = []
    for regime in REGIMES:
        for control in ("one-per-cell", "appearance", "random-groups"):
            delta = {
                image: fmean(errors[regime, "heading-bins", image]) - fmean(errors[regime, control, image])
                for image in attempts
            }
            attempt_sums = np.array([sum(delta[i] for i in group) for group in groups])
            low, high = np.quantile(attempt_sums[bootstrap].sum(axis=1) / draws, (0.025, 0.975))
            comparisons.append({"regime": regime, "contrast": f"heading-bins minus {control}",
                                "mean_delta_m": fmean(delta.values()), "ci_low_m": float(low), "ci_high_m": float(high),
                                "photo_attempts": len(groups)})
    return comparisons


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--salad-run", type=Path, default=Path("runs/image2gps-salad-frozen"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
    metadata = json.loads((args.salad_run / "features.json").read_text())
    features = torch.cat([normalize(load_salad_features(metadata["splits"][split], samples)["descriptor"].float(), dim=1)
                          for split, samples in (("training", train), ("validation", validation))])
    samples = train + validation
    rounds = defaultdict(list)
    for index, sample in enumerate(samples):
        if not sample.is_video_frame:
            rounds[sample.recording.partition("/")[0]].append(index)
    if len(rounds) != 5:
        raise ValueError(f"Expected five still-photo rounds, got {len(rounds)}")
    n_photos = sum(map(len, rounds.values()))
    print(f"{n_photos} query photos across five rounds, {len(samples) - n_photos} video frames", flush=True)
    rows = []
    for name, held_out in sorted(rounds.items()):
        excluded = set(held_out)
        gallery = [i for i in range(len(samples)) if i not in excluded]
        rows.extend(score_fold(name, [samples[i] for i in gallery], [samples[i] for i in held_out],
                               features[gallery], features[held_out]))
        print(f"Completed {name}: {len(held_out)} held-out photos", flush=True)
    per_seed, summary = aggregate(rows)
    args.output.mkdir(parents=True)
    save_csv(args.output / "predictions.csv", rows)
    save_csv(args.output / "per-seed.csv", per_seed)
    save_csv(args.output / "summary.csv", summary)
    save_csv(args.output / "paired-deltas.csv", paired_intervals(rows))
    for row in summary:
        if row["round"] == "pooled":
            print(row["regime"], row["variant"], " / ".join(f"{row[key]:.2f}" for key in ("mean", "p50", "p90")), flush=True)


if __name__ == "__main__":
    main()
