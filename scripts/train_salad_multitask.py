"""Test GPS and yaw supervision on the shared SALAD retrieval adapter."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import fmean

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from scripts.run_dinov2_partial_finetune import heading_errors_deg
from scripts.run_heading_retrieval import error_summary
from scripts.run_retrieval_positions import read_predictions
from scripts.run_salad_retrieval import load_salad_features
from scripts.run_zone_query_ablation import save_csv
from scripts.train_salad_metric import (
    DescriptorAdapter, MatchSampler, coordinates, position_metrics, predict, scoring_groups,
    training_loss, validation_score,
)


class MultiTaskAdapter(nn.Module):
    def __init__(self, max_residual):
        super().__init__()
        self.adapter = DescriptorAdapter(max_residual)
        self.head_norm = nn.LayerNorm(128)
        self.gps_head = nn.Linear(128, 2)
        self.heading_head = nn.Linear(128, 2)

    def forward(self, features):
        shared = self.adapter.layers[:2](features)
        heads = self.head_norm(shared)
        return self.adapter.adapt(features, shared), self.gps_head(heads), self.heading_head(heads)


@torch.no_grad()
def evaluate(args, name, model, features, samples, frame, *, final, heading):
    model.eval()
    gallery = torch.cat([model(rows)[0] for rows in features["training"].split(256)])
    gps, yaw = [], []
    for split in (("validation", "test") if final else ("validation",)):
        descriptors, direct, bearings = map(torch.cat, zip(*(model(rows) for rows in features[split].split(256))))
        retrieval = predict(samples["training"], frame, gallery, descriptors)
        for output, position in (("retrieval", retrieval), ("gps-head", direct)):
            gps.extend(position_metrics(args, f"{name}-{output}", split, position, samples[split],
                                        frame, samples["training"], export=final))
        if heading and split == "validation":
            angular = heading_errors_deg(bearings, torch.tensor([sample.heading for sample in samples[split]])).tolist()
            yaw.extend({"variant": name, "split": split, "group": group,
                        **error_summary([angular[i] for i in indices])}
                       for group, indices in scoring_groups(samples[split], frame, samples["training"], split).items())
    return gps, yaw


def fit(args, name, heading_weight, features, sampler, samples, frame):
    torch.manual_seed(args.seed)
    module = MultiTaskAdapter(args.max_residual)
    optimizer = torch.optim.AdamW([
        {"params": module.adapter.parameters(), "lr": 3e-5},
        {"params": [*module.head_norm.parameters(), *module.gps_head.parameters(), *module.heading_head.parameters()],
         "lr": 0.003},
    ], weight_decay=0.01)
    target_gps = coordinates(samples["training"], frame).float()
    target_heading = sampler.yaw
    best, history = math.inf, []
    for epoch in range(1, args.epochs + 1):
        if epoch == 7:
            for group in optimizer.param_groups:
                group["lr"] /= 3
        module.train()
        losses = []
        for query, matches in sampler.batches(96, epoch, args.seed, False):
            indices, inverse = torch.cat((query, matches.flatten())).unique(return_inverse=True)
            descriptors, positions, yaw = module(features["training"][indices])
            queries = inverse[:len(query)]
            paired = inverse[len(query):].reshape_as(matches)
            retrieval_loss = training_loss(descriptors, queries, paired)
            gps_loss = F.smooth_l1_loss(positions[queries], target_gps[query])
            heading_loss = F.mse_loss(yaw[queries], target_heading[query])
            loss = retrieval_loss + args.gps_weight * gps_loss + heading_weight * heading_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses.append((retrieval_loss.item(), gps_loss.item(), heading_loss.item()))
        gps, heading = evaluate(args, name, module, features, samples, frame, final=False, heading=heading_weight > 0)
        retrieval = validation_score([row for row in gps if row["variant"] == f"{name}-retrieval"])
        direct = validation_score([row for row in gps if row["variant"] == f"{name}-gps-head"])
        mae = next((row["mean"] for row in heading if row["group"] == "all"), None)
        losses_mean = dict(zip(("retrieval", "gps", "heading"), map(fmean, zip(*losses))))
        history.append({"epoch": epoch, "training_loss": losses_mean, "validation_retrieval_mean_m": retrieval,
                        "validation_gps_head_mean_m": direct, "validation_heading_mae_deg": mae})
        if retrieval < best:
            best = retrieval
            checkpoint = {"epoch": epoch, "model": {key: value.detach().clone() for key, value in module.state_dict().items()},
                          "heading_weight": heading_weight, "gps_weight": args.gps_weight,
                          "salad_run": str(args.salad_run), "seed": args.seed, "gps_frame": asdict(frame),
                          "max_residual": args.max_residual}
        suffix = f", heading MAE {mae:.2f} deg" if mae is not None else ""
        print(f"{name} epoch {epoch}: retrieval {retrieval:.2f} m, GPS head {direct:.2f} m{suffix}", flush=True)
    module.load_state_dict(checkpoint["model"])
    folder = args.output / name
    folder.mkdir()
    torch.save(checkpoint, folder / "checkpoint.pt")
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"{name} selected epoch {checkpoint['epoch']}", flush=True)
    return evaluate(args, name, module, features, samples, frame, final=True, heading=heading_weight > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salad-run", type=Path, default=Path("runs/image2gps-salad-frozen"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--control", type=Path, required=True, help="metric-only adapter run with matching seed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--gps-weight", type=float, default=0.25)
    parser.add_argument("--heading-weight", type=float, default=0.10)
    parser.add_argument("--max-residual", type=float, default=0.15)
    args = parser.parse_args()
    numeric = (args.gps_weight, args.heading_weight, args.max_residual)
    if args.epochs < 1 or any(not math.isfinite(value) or value <= 0 for value in numeric):
        parser.error("Set positive epochs, auxiliary weights, and residual bound.")
    if args.output.exists():
        parser.error("Choose a new output directory.")

    torch.set_num_threads(4)
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    samples = {"training": train, "validation": validation, "test": test}
    frame = GPSFrame.fit(train)
    for split in ("validation", "test"):
        read_predictions(args.control / "salad-adapter-gps" / f"{split}_predictions.csv", samples[split])
    with (args.control / "summary.csv").open(newline="") as handle:
        controls = [row for row in csv.DictReader(handle) if row["variant"] in ("salad-global-control", "salad-adapter-gps")]
    for row in controls:
        if row["variant"] == "salad-adapter-gps":
            row["variant"] = "salad-metric-only-adapter"
    paths = json.loads((args.salad_run / "features.json").read_text())["splits"]
    features = {split: F.normalize(load_salad_features(paths[split], rows)["descriptor"].float(), dim=1)
                for split, rows in samples.items()}
    sampler = MatchSampler(train, frame, features["training"])
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    summary = controls
    for name, weight in (("gps-aux", 0), ("gps-and-heading-aux", args.heading_weight)):
        gps, heading = fit(args, name, weight, features, sampler, samples, frame)
        summary.extend(gps)
        save_csv(args.output / "summary.csv", summary)
        if heading:
            save_csv(args.output / "heading_summary.csv", heading)
    for row in summary:
        if row["group"] == "all":
            print(row["variant"], row["split"], " / ".join(f"{float(row[k]):.2f}" for k in ("mean", "p50", "p90")))


if __name__ == "__main__":
    main()
