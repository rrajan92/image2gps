"""k-NN GPS retrieval on cached frozen DINOv2 features (see extract_retrieval_features.py).

Prediction for a query = softmax(similarity / T)-weighted average of the GPS of its
top-k most cosine-similar database images. Nothing is trained.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

HIDDEN = 384
EARTH_RADIUS_M = 6_371_008.8
PARTS = {
    "cls": slice(0, HIDDEN),
    "strips": slice(HIDDEN, 5 * HIDDEN),
    "gem": slice(5 * HIDDEN, 6 * HIDDEN),
}


def descriptor(features, parts):
    """L2-normalize each part, concatenate, and L2-normalize again (equal part weights)."""
    pieces = [torch.nn.functional.normalize(features[:, PARTS[p]].float(), dim=1) for p in parts]
    return torch.nn.functional.normalize(torch.cat(pieces, dim=1), dim=1)


def haversine_m(a, b):
    a, b = np.radians(np.asarray(a, dtype=np.float64)), np.radians(np.asarray(b, dtype=np.float64))
    dlat, dlon = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def knn_predict(query, database, db_gps, k, temperature):
    """Similarity-weighted mean GPS of the k nearest database images (cosine similarity)."""
    sims = query @ database.T
    top_sims, top_idx = sims.topk(k, dim=1)
    if temperature is None:
        weights = torch.full_like(top_sims, 1.0 / k, dtype=torch.float64)
    else:
        weights = torch.softmax(top_sims.double() / temperature, dim=1)  # float64: weights multiply raw degrees
    gps = db_gps[top_idx]  # (Q, k, 2) in degrees; a local weighted mean is fine at campus scale
    return (weights.unsqueeze(-1).double() * gps).sum(dim=1).numpy(), top_sims[:, 0].numpy()


def summary(errors):
    return {
        "mean_m": float(np.mean(errors)),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
    }


def load(cache, split):
    return torch.load(Path(cache) / f"{split}.pt", weights_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/.retrieval-features"))
    parser.add_argument("--output", type=Path, default=Path("runs/retrieval-sweep"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    train, val = load(args.cache, "train"), load(args.cache, "validation")
    val_gps = val["gps"].numpy()
    is_video = train["is_video_frame"]
    sessions = np.array(["A" if "_A/" in n else "B" for n in val["names"]])
    databases = {
        "all": torch.ones(len(is_video), dtype=torch.bool),
        "photos": ~is_video,
        "video": is_video,
    }
    part_sets = [("cls",), ("gem",), ("strips",), ("cls", "gem"), ("cls", "gem", "strips")]
    ks = (1, 2, 3, 5, 8, 10, 15, 20, 30)
    temps = (None, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005)

    rows = []
    for db_name, mask in databases.items():
        db_gps = train["gps"][mask]
        for parts in part_sets:
            q = descriptor(val["features"], parts)
            d = descriptor(train["features"][mask], parts)
            for k in ks:
                for t in temps:
                    pred, _ = knn_predict(q, d, db_gps, k, t)
                    err = haversine_m(pred, val_gps)
                    rows.append({
                        "database": db_name, "features": "+".join(parts), "k": k,
                        "temperature": "uniform" if t is None else t,
                        **summary(err),
                        "mean_A_m": float(err[sessions == "A"].mean()),
                        "mean_B_m": float(err[sessions == "B"].mean()),
                    })
    with (args.output / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    rows.sort(key=lambda r: r["mean_m"])
    print("Top 15 configurations by validation mean:")
    for r in rows[:15]:
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
    # Best per feature set / database, to show which choices matter.
    print("\nBest per (database, features):")
    seen = set()
    for r in rows:
        key = (r["database"], r["features"])
        if key not in seen:
            seen.add(key)
            print(f"  {key}: mean {r['mean_m']:.2f}  median {r['median_m']:.2f}  p90 {r['p90_m']:.2f}"
                  f"  (k={r['k']}, T={r['temperature']})")
    # Split-half honesty check: pick (k, T, features, db) on session A, report on B, and vice versa.
    for pick, report in (("A", "B"), ("B", "A")):
        best = min(rows, key=lambda r: r[f"mean_{pick}_m"])
        print(f"\nTuned on {pick} -> {report}: {best[f'mean_{report}_m']:.2f} m"
              f" (best possible on {report}: {min(r[f'mean_{report}_m'] for r in rows):.2f} m;"
              f" config {best['database']}, {best['features']}, k={best['k']}, T={best['temperature']})")


if __name__ == "__main__":
    main()
