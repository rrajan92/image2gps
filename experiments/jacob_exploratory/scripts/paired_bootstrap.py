"""Per-image paired comparison and attempt-level bootstrap: blend vs regression (known-locations regime)."""

import argparse
import csv
import re

import numpy as np

from scripts.retrieval_eval import descriptor, haversine_m, load
from scripts.retrieval_fusion import regression_predictions
from scripts.retrieval_robustness import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=(0.7, 1.0))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    parts = ("cls", "gem", "strips")
    sims = descriptor(val["features"], parts) @ descriptor(train["features"], parts).T
    sims = sims.masked_fill(train["is_video_frame"][None, :], -2)
    retrieved = predict(sims, train["gps"], 10, 0.005)
    regressed = regression_predictions(args.regression, val["names"])
    truth = val["gps"].numpy()
    e_reg = haversine_m(regressed, truth)
    attempts = np.array([re.sub(r"/[^/]+$", "", n) for n in val["names"]])
    groups = {a: np.flatnonzero(attempts == a) for a in np.unique(attempts)}
    keys = list(groups)
    rng = np.random.default_rng(5190)
    rows = []
    for w in args.weights:
        e_new = haversine_m(w * retrieved + (1 - w) * regressed, truth)
        diff = e_new - e_reg
        boot = []
        for _ in range(5000):
            pick = np.concatenate([groups[keys[i]] for i in rng.integers(len(keys), size=len(keys))])
            boot.append(diff[pick].mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        att = np.array([diff[groups[k]].mean() for k in keys])
        print(f"w={w}: mean {e_reg.mean():.2f} -> {e_new.mean():.2f} m (diff {diff.mean():+.2f}, 95% attempt-bootstrap CI "
              f"[{lo:+.2f}, {hi:+.2f}]); images better {int((diff < -1).sum())}, worse {int((diff > 1).sum())}, "
              f"within 1 m {int((abs(diff) <= 1).sum())}; attempts better {int((att < 0).sum())}/{len(att)}")
        rows.append((w, e_new))
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "error_regression_m"] + [f"error_blend_w{w}_m" for w, _ in rows])
        for i, name in enumerate(val["names"]):
            writer.writerow([name, e_reg[i]] + [e[i] for _, e in rows])


if __name__ == "__main__":
    main()
