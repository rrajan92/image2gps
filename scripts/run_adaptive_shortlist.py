"""Calibrate and cross-check conditional widening of the deployed patch shortlist."""

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.retrieval import candidate_spread_m, descriptor, weighted_position
from image2gps.train import write_predictions
from scripts.run_anchor_ranker import make_gallery
from scripts.run_heading_retrieval import add_retrieval_arguments, cached_clean_views, error_summary
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_relative_yaw_verification import RetrievalFold
from scripts.run_retrieval_positions import read_predictions
from submission.verify_submission import reference_model


WIDTHS = (5, 10, 20)
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


@dataclass(frozen=True)
class ExpansionRule:
    width: int = 5
    weak_visual: float | None = None
    wide_spread_m: float | None = None

    def choices(self, visual, spread):
        selected = torch.zeros_like(visual, dtype=torch.bool)
        if self.weak_visual is not None:
            selected |= visual <= self.weak_visual
        if self.wide_spread_m is not None:
            selected |= spread >= self.wide_spread_m
        return selected.long() * WIDTHS.index(self.width)


def fit_rule(family, visual, spread, errors):
    weak = torch.quantile(visual, visual.new_tensor(QUANTILES)).tolist()
    disjoint = torch.quantile(spread, spread.new_tensor(QUANTILES)).tolist()
    cutoffs = {
        "visual": list(product(weak, (None,))),
        "spread": list(product((None,), disjoint)),
        "either": list(product(weak, disjoint)),
    }
    rules = [ExpansionRule()]
    for variant in cutoffs if family == "adaptive" else (family,):
        rules.extend(ExpansionRule(width, low, high) for width in WIDTHS[1:] for low, high in cutoffs[variant])
    query = torch.arange(len(errors))

    def objective(rule):
        choices = rule.choices(visual, spread)
        return errors[query, choices].mean().item(), choices.count_nonzero().item(), rule.width

    return min(rules, key=objective)


def read_widths(folder, split, samples):
    variants = ("incumbent", "patch-rerank-10", "patch-rerank-20")
    return [read_predictions(folder / f"{split}_{variant}.csv", samples) for variant in variants]


def evidence(args, config, model, frame, bank, gallery, samples, split):
    fold = RetrievalFold(args, config, model, bank, frame, gallery, samples, split)
    scores, _ = fold.base_scores(fold.yaw, config["heading_weight"])
    location, weights = weighted_position(scores, fold.points, args.temperature)
    replay = fold.neural.lerp(location, fold.gate[:, None])
    for point, row in zip(replay.tolist(), fold.saved):
        expected = float(row["predicted_latitude"]), float(row["predicted_longitude"])
        if distance_m(frame.decode(point), expected) > 0.02:
            raise ValueError("Replayed incumbent does not match the exported GPS predictions")
    # The policy uses the best prototype cosine and dispersion after patch reranking, before widening.
    visual = fold.similarity.amax(dim=1)
    spread = candidate_spread_m(fold.points, location, weights, frame.scale_m)
    return visual, spread


def report_widths(args, split, choices, predictions, sessions, summary):
    for name, selected in choices.items():
        rows = [{**predictions[variant][i], "candidates": WIDTHS[variant]} for i, variant in enumerate(selected.tolist())]
        write_predictions(args.output / f"{split}_{name}.csv", rows)
        for group, indices in {"all": range(len(rows)), **sessions}.items():
            metrics = error_summary([float(rows[i]["error_m"]) for i in indices])
            counts = {f"width_{w}": sum(rows[i]["candidates"] == w for i in indices) for w in WIDTHS}
            summary.append({"split": split, "variant": name, "group": group, **metrics, **counts})
            if group == "all":
                formatted = " / ".join(f"{metrics[key]:.2f}" for key in ("mean", "p50", "p90"))
                print(split, name, formatted, counts, flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--width-run", type=Path, required=True, help="anchor-ranker run with fixed-width 5, 10 and 20 outputs")
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    args.candidates, args.temperature = config["candidates"], config["temperature"]
    if args.candidates != WIDTHS[0]:
        parser.error("The reference submission must use five candidates")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = patch_feature_model(reference_model(checkpoint))
    frame = GPSFrame(**checkpoint["gps_frame"])
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    spatial = cached_clean_views(model, train, frame, args, "training")
    descriptors = descriptor(spatial, model.hidden_size)
    patches = F.normalize(spatial[:, model.spatial_base_width:].reshape(len(train), 16, model.hidden_size), dim=-1)
    headings = torch.tensor([sample.heading for sample in train], dtype=patches.dtype)
    bank, gallery = make_gallery(train, frame, args, descriptors, headings, patches)
    args.output.mkdir(parents=True, exist_ok=False)
    sessions = defaultdict(list)
    for index, sample in enumerate(validation):
        sessions[sample.recording.partition("/")[0]].append(index)
    if len(sessions) < 2:
        raise ValueError("Calibration requires at least two held-out capture sessions")
    results, rules = [], {}
    test_rules = {}
    for split, samples in (("validation", validation), ("test", test)):
        predictions = read_widths(args.width_run, split, samples)
        errors = torch.tensor([[float(row["error_m"]) for row in variant] for variant in predictions], dtype=torch.float64).T
        visual, spread = evidence(args, config, model, frame, bank, gallery, samples, split)
        choices = {f"fixed-{width}": torch.full((len(samples),), index, dtype=torch.long)
                   for index, width in enumerate(WIDTHS)}
        choices["width-oracle"] = errors.argmin(dim=1)
        for family in ("visual", "spread", "either", "adaptive"):
            if split == "validation":
                selected = torch.zeros(len(samples), dtype=torch.long)
                rules[family] = {}
                for held, rows in sessions.items():
                    calibrate = [i for name, indices in sessions.items() if name != held for i in indices]
                    rule = fit_rule(family, visual[calibrate], spread[calibrate], errors[calibrate])
                    rules[family][held] = asdict(rule)
                    selected[rows] = rule.choices(visual[rows], spread[rows])
                test_rules[family] = fit_rule(family, visual, spread, errors)
                choices[family] = selected
            else:
                choices[family] = test_rules[family].choices(visual, spread)
        report_widths(args, split, choices, predictions, sessions if split == "validation" else {}, results)
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.output / "rules.json").write_text(json.dumps({"held_out_session": rules,
        "local_test": {key: asdict(value) for key, value in test_rules.items()}}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
