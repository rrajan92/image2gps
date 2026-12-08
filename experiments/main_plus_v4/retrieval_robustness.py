"""Stress tests for k-NN retrieval on validation.

1. Point holdout: for each validation query, remove every training photo taken at the same
   numbered photo point (e.g. P001) from the database. This approximates leaderboard images taken
   at spots our team never photographed, where only nearby points and video frames can match.
2. Grid subsampling (Austin's lightweight k-NN): keep at most N images per 10 x 10 m cell.
"""

import argparse
import re

import numpy as np
import torch

from image2gps.data import GPSFrame
from experiments.main_plus_v4.retrieval_eval import descriptor, haversine_m, load, summary


def point_id(name):
    match = re.search(r"/(P\d+)/", name)
    return match.group(1) if match else None


def predict(sims, db_gps, k, temperature):
    top, idx = sims.topk(k, dim=1)
    w = torch.softmax(top.double() / temperature, dim=1)  # float64: weights multiply raw degrees
    return (w.unsqueeze(-1) * db_gps[idx]).sum(1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", default=("cls", "gem", "strips"))
    args = parser.parse_args()
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    truth = val["gps"].numpy()
    q, d = descriptor(val["features"], args.parts), descriptor(train["features"], args.parts)
    sims_all = q @ d.T
    video = train["is_video_frame"]
    train_points = np.array([point_id(n) for n in train["names"]])
    val_points = np.array([point_id(n) for n in val["names"]])
    same_point = torch.from_numpy(val_points[:, None] == train_points[None, :])
    print(f"validation points: {len(set(val_points))}; with same-point training photos: "
          f"{int(same_point.any(1).sum())}/{len(val_points)} queries")

    settings = [(k, t) for k in (1, 3, 5, 10, 20) for t in (0.005, 0.01, 0.02)]
    for label, keep in (("photos", ~video), ("all", torch.ones_like(video))):
        for holdout in (False, True):
            sims = sims_all.clone()
            sims[:, ~keep] = -2
            if holdout:
                sims[same_point] = -2
            best = None
            for k, t in settings:
                err = haversine_m(predict(sims, train["gps"], k, t), truth)
                if best is None or err.mean() < best[2].mean():
                    best = (k, t, err)
            k, t, err = best
            fixed = haversine_m(predict(sims, train["gps"], 10, 0.005), truth)
            print(f"db={label:6s} point-holdout={holdout!s:5s}  best k={k:2d} T={t}: {summary(err)}"
                  f" | fixed k=10,T=0.005 mean {fixed.mean():.2f}")

    # Grid subsampling, as in the team's lightweight k-NN (10 m cells, a couple per cell).
    frame = GPSFrame(*np.asarray(train["gps"]).mean(0), 1.0)
    cells = {}
    rng = np.random.default_rng(5190)
    for i in rng.permutation(len(train["names"])):
        east, north = frame.encode(tuple(train["gps"][i].tolist()))
        cells.setdefault((int(east // 10), int(north // 10)), []).append(i)
    for per_cell in (1, 2, 5):
        kept = torch.tensor(sorted(j for members in cells.values() for j in members[:per_cell]))
        sims = sims_all[:, kept]
        best = min((haversine_m(predict(sims, train["gps"][kept], k, t), truth) for k, t in settings),
                   key=lambda e: e.mean())
        print(f"grid 10 m, <= {per_cell}/cell: {len(kept)} images -> {summary(best)}")


if __name__ == "__main__":
    main()
