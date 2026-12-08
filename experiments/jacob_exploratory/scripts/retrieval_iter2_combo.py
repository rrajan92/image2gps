"""Iteration 2, step 2: geo-aware descriptor (DINOv2 + regression hidden layer) and a spread-gated blend,
scored in both regimes (K: known locations, N: all validation-point photos removed from training and
database, using the regression model retrained without them). Includes split-half selection."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from scripts.retrieval_eval import descriptor, haversine_m, load
from scripts.retrieval_fusion import regression_predictions
from scripts.retrieval_iter2 import knn, point_id, regression_hidden

PARTS = ("cls", "gem", "strips")
REGIMES = {
    "K": ("runs/baseline-repro/checkpoint.pt", "runs/baseline-repro/validation_predictions.csv"),
    "N": ("runs/regression-new-locations/checkpoint.pt", "runs/regression-new-locations/validation_predictions.csv"),
}


def main():
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    truth = val["gps"].numpy()
    sessions = np.array(["A" if "_A/" in n else "B" for n in val["names"]])
    val_points = {point_id(n) for n in val["names"]}
    at_val_point = torch.tensor([point_id(n) in val_points for n in train["names"]])
    photos = ~train["is_video_frame"]
    qd = descriptor(val["features"], PARTS)

    cache = {}
    for regime, (ckpt, csv_path) in REGIMES.items():
        keep = photos & ~at_val_point if regime == "N" else photos
        dd = descriptor(train["features"][keep], PARTS)
        q_sh, _ = regression_hidden(ckpt, val["features"])
        d_sh, _ = regression_hidden(ckpt, train["features"][keep])
        reg = regression_predictions(csv_path, val["names"])
        for beta in (0.0, 0.5):
            q = F.normalize(torch.cat((qd, beta * F.normalize(q_sh, dim=1)), 1), dim=1)
            d = F.normalize(torch.cat((dd, beta * F.normalize(d_sh, dim=1)), 1), dim=1)
            for t in (0.005, 0.01):
                pred, spread, _ = knn(q, d, train["gps"][keep], 10, t, return_spread=True)
                cache[regime, beta, t] = (pred, spread, reg)

    # Configurations: fixed blend weight, or spread gate (w_hi when neighbours agree, w_lo otherwise).
    configs = [("fixed", beta, t, w, w, 0.0) for beta in (0.0, 0.5) for t in (0.005, 0.01)
               for w in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    configs += [("gate", beta, t, hi, lo, tau) for beta in (0.0, 0.5) for t in (0.005, 0.01)
                for hi, lo, tau in itertools.product((0.8, 0.9, 1.0), (0.2, 0.3, 0.5), (10.0, 20.0, 30.0, 50.0))]
    rows = []
    for kind, beta, t, hi, lo, tau in configs:
        out = {"kind": kind, "beta": beta, "T": t, "w_hi": hi, "w_lo": lo, "tau_m": tau}
        for regime in ("K", "N"):
            pred, spread, reg = cache[regime, beta, t]
            w = (np.where(spread <= tau, hi, lo) if kind == "gate" else np.full(len(spread), hi))[:, None]
            e = haversine_m(w * pred + (1 - w) * reg, truth)
            out.update({f"{regime}_mean": e.mean(), f"{regime}_median": np.median(e),
                        f"{regime}_p90": np.percentile(e, 90),
                        f"{regime}_A": e[sessions == "A"].mean(), f"{regime}_B": e[sessions == "B"].mean()})
        rows.append(out)

    def show(r):
        return (f"{r['kind']:5s} beta={r['beta']} T={r['T']} w_hi={r['w_hi']} w_lo={r['w_lo']} tau={r['tau_m']:4.0f} | "
                f"K {r['K_mean']:.2f} (med {r['K_median']:.2f}, p90 {r['K_p90']:.2f}, A {r['K_A']:.2f}, B {r['K_B']:.2f}) | "
                f"N {r['N_mean']:.2f} (med {r['N_median']:.2f})")

    print("Reference rows:")
    for r in rows:
        if r["kind"] == "fixed" and r["T"] == 0.005 and r["w_hi"] in (0.7, 0.8, 1.0):
            print("  " + show(r))
    print("\nBest 8 by K mean:")
    for r in sorted(rows, key=lambda r: r["K_mean"])[:8]:
        print("  " + show(r))
    for kind in ("fixed", "gate"):
        for beta in (0.0, 0.5):
            group = [r for r in rows if r["kind"] == kind and r["beta"] == beta]
            a, b = min(group, key=lambda r: r["K_A"]), min(group, key=lambda r: r["K_B"])
            print(f"\nsplit-half {kind} beta={beta}: tuned on A -> B {a['K_B']:.2f} (best B {b['K_B']:.2f}); "
                  f"tuned on B -> A {b['K_A']:.2f} (best A {a['K_A']:.2f}); best overall K {min(r['K_mean'] for r in group):.2f}")
            print("   A-pick: " + show(a))
            print("   B-pick: " + show(b))
    import csv
    with open("runs/fusion/iter2_combo.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
