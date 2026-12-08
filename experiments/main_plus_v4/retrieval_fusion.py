"""Blend k-NN retrieval with regression predictions, scored in two regimes.

K ("known locations"): the normal session holdout. Every validation photo point also has
   training photos from other sessions. Regression = the normal model; retrieval database =
   the training fold.
N ("new locations"): every training photo taken at any of the 68 validation points is removed,
   from both the regression model's training set and the retrieval database. This mimics
   leaderboard photos taken at spots our team never photographed.

prediction = w * retrieval + (1 - w) * regression. Also writes a per-image paired comparison.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.main_plus_v4.retrieval_eval import descriptor, haversine_m, load, summary
from experiments.main_plus_v4.retrieval_robustness import point_id, predict


def regression_predictions(path, names):
    with Path(path).open(encoding="utf-8") as f:
        rows = {r["image"]: r for r in csv.DictReader(f)}
    return np.array([[float(rows[n]["predicted_latitude"]), float(rows[n]["predicted_longitude"])] for n in names])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression-known", type=Path, required=True)
    parser.add_argument("--regression-new", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.005)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    truth = val["gps"].numpy()
    sessions = np.array(["A" if "_A/" in n else "B" for n in val["names"]])
    parts = ("cls", "gem", "strips")
    sims = descriptor(val["features"], parts) @ descriptor(train["features"], parts).T
    photos = ~train["is_video_frame"]
    val_points = {point_id(n) for n in val["names"]}
    at_val_point = torch.tensor([point_id(n) in val_points for n in train["names"]])
    regression = {"K": regression_predictions(args.regression_known, val["names"]),
                  "N": regression_predictions(args.regression_new, val["names"])}

    rows, retrieved_by = [], {}
    for db, base in (("photos", photos), ("all", torch.ones_like(photos))):
        for regime in ("K", "N"):
            keep = base & ~at_val_point if regime == "N" else base
            retrieved = predict(sims.masked_fill(~keep, -2), train["gps"], args.k, args.temperature)
            retrieved_by[db, regime] = retrieved
            for w in np.round(np.arange(0, 1.001, 0.1), 2):
                err = haversine_m(w * retrieved + (1 - w) * regression[regime], truth)
                rows.append({"database": db, "regime": regime, "retrieval_weight": w, **summary(err),
                             "mean_A_m": err[sessions == "A"].mean(), "mean_B_m": err[sessions == "B"].mean()})
    with (args.output / "fusion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'db':7s} {'w':>4s} | {'K mean':>7s} {'K med':>6s} {'K p90':>6s} | {'N mean':>7s} {'N med':>6s} {'N p90':>6s}")
    for db in ("photos", "all"):
        for w in np.round(np.arange(0, 1.001, 0.1), 2):
            k = next(r for r in rows if r["database"] == db and r["regime"] == "K" and r["retrieval_weight"] == w)
            n = next(r for r in rows if r["database"] == db and r["regime"] == "N" and r["retrieval_weight"] == w)
            print(f"{db:7s} {w:4.1f} | {k['mean_m']:7.2f} {k['median_m']:6.2f} {k['p90_m']:6.2f} |"
                  f" {n['mean_m']:7.2f} {n['median_m']:6.2f} {n['p90_m']:6.2f}   (K: A {k['mean_A_m']:.1f}, B {k['mean_B_m']:.1f})")

    # Per-image paired comparison in the known regime, for any chosen setting.
    with (args.output / "paired_known.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "error_regression_m", "error_retrieval_photos_m", "error_retrieval_all_m"])
        e_reg = haversine_m(regression["K"], truth)
        e_ph = haversine_m(retrieved_by["photos", "K"], truth)
        e_all = haversine_m(retrieved_by["all", "K"], truth)
        for row in zip(val["names"], e_reg, e_ph, e_all):
            writer.writerow(row)


if __name__ == "__main__":
    main()
