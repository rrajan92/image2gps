"""Multi-head version of the heading-aware lookup: retrain the joint GPS + heading model with a larger heading
loss weight, then use that same model for everything: its regression output (20% of the blend), its shared
projection (in the fingerprint) and its heading head (the lookup bonus  lam * (h_pred . h_db)).

Compares heading weights 0.05 (the current config / v3) to 1.0 in both regimes. Reference = v3 (weight 0.05,
lam = 0). Writes runs/fusion/heading_joint.csv.
"""

import csv

import numpy as np
import torch
from torch.nn import functional as F

from scripts.heading_lookup import BETA, DELTA, K, LAMBDAS, PARTS, SEED, T, W, angle_error, checkpoint_outputs
from scripts.retrieval_eval import descriptor, haversine_m, load
from scripts.retrieval_fusion import regression_predictions
from scripts.retrieval_iter2 import point_id

MODELS = {  # heading loss weight -> {regime: run directory}
    0.05: {"K": "runs/baseline-repro", "N": "runs/regression-new-locations"},
    0.25: {"K": "runs/joint-heading-0.25-known", "N": "runs/joint-heading-0.25-newloc"},
    0.5: {"K": "runs/joint-heading-0.5-known", "N": "runs/joint-heading-0.5-newloc"},
    1.0: {"K": "runs/joint-heading-1.0-known", "N": "runs/joint-heading-1.0-newloc"},
}


def bootstrap_ci(diff, attempts, n=2000):
    groups = [np.flatnonzero(attempts == a) for a in np.unique(attempts)]
    rng = np.random.default_rng(SEED)
    boots = [diff[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])].mean()
             for _ in range(n)]
    return np.percentile(boots, [2.5, 97.5])


def main():
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    truth = val["gps"].numpy()
    sess = np.array(["A" if "_A/" in n else "B" for n in val["names"]])
    attempts = np.array(["/".join(n.split("/")[:-1]) for n in val["names"]])
    val_points = {point_id(n) for n in val["names"]}
    at_val_point = torch.tensor([point_id(n) in val_points for n in train["names"]])
    q_parts = descriptor(val["features"], PARTS)
    rows, reference = [], {}
    for regime in ("K", "N"):
        keep = ~at_val_point if regime == "N" else torch.ones(len(train["names"]), dtype=torch.bool)
        d_parts = descriptor(train["features"][keep], PARTS)
        db_gps, db_head = train["gps"][keep].double(), train["heading"][keep].double()
        video = train["is_video_frame"][keep].float()[None, :]
        print(f"\n[{regime}] heading weight | regression only | heading error (median, within 45) | "
              f"lookup blend at lam = {', '.join(map(str, LAMBDAS))}")
        for hw, runs in MODELS.items():
            run = runs[regime]
            q_sh, q_head = checkpoint_outputs(f"{run}/checkpoint.pt", val["features"])
            d_sh, _ = checkpoint_outputs(f"{run}/checkpoint.pt", train["features"][keep])
            reg = regression_predictions(f"{run}/validation_predictions.csv", val["names"])
            q = F.normalize(torch.cat((q_parts, BETA * F.normalize(q_sh, dim=1)), 1), dim=1)
            d = F.normalize(torch.cat((d_parts, BETA * F.normalize(d_sh, dim=1)), 1), dim=1)
            base = (q @ d.T - DELTA * video).double()
            bonus = q_head.double() @ db_head.T

            def errors(lam):
                top, i = (base + lam * bonus).topk(K, dim=1)
                lookup = (torch.softmax(top / T, dim=1).unsqueeze(-1) * db_gps[i]).sum(1).numpy()
                return haversine_m(W * lookup + (1 - W) * reg, truth)

            per_lam = {lam: errors(lam) for lam in LAMBDAS}
            if hw == 0.05:
                reference[regime] = per_lam[0.0]
            reg_err = haversine_m(reg, truth)
            head_err = angle_error(q_head.numpy(), val["heading"].numpy())
            print(f"[{regime}] {hw:<5} | {reg_err.mean():6.2f} | {np.median(head_err):5.1f} deg, {np.mean(head_err <= 45):.0%} | "
                  + "  ".join(f"{e.mean():6.2f}" for e in per_lam.values()))
            for lam, e in per_lam.items():
                rows.append({"regime": regime, "heading_weight": hw, "lambda": lam, "mean": e.mean(),
                             "median": np.median(e), "A": e[sess == "A"].mean(), "B": e[sess == "B"].mean(),
                             "regression_mean": reg_err.mean(), "heading_median_deg": np.median(head_err)})
            # Split-half for lam (heading weight fixed), and best lam vs the v3 reference with a bootstrap CI.
            ref = reference[regime]
            pick_a = min(LAMBDAS, key=lambda lam: per_lam[lam][sess == "A"].mean())
            pick_b = min(LAMBDAS, key=lambda lam: per_lam[lam][sess == "B"].mean())
            best = min(LAMBDAS, key=lambda lam: per_lam[lam].mean())
            diff = per_lam[best] - ref
            lo, hi = bootstrap_ci(diff, attempts)
            print(f"        best lam={best}: {diff.mean():+.2f} m vs v3 [95% CI {lo:+.2f}, {hi:+.2f}]; split-half: "
                  f"lam on A={pick_a} -> B {per_lam[pick_a][sess == 'B'].mean() - ref[sess == 'B'].mean():+.2f} m, "
                  f"lam on B={pick_b} -> A {per_lam[pick_b][sess == 'A'].mean() - ref[sess == 'A'].mean():+.2f} m")
    with open("runs/fusion/heading_joint.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
