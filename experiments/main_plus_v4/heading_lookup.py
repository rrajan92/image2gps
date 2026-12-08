"""Heading-aware k-NN lookup: train a dedicated heading predictor on cached features, then add a
heading-agreement bonus to the v3 lookup similarity:

    adjusted similarity = similarity + lam * (h_pred . h_db)

h_pred is the predicted (sin, cos) of the query (its length is the predictor's confidence) and h_db the
recorded compass heading of each database image. Settings of the heading predictor are chosen on an inner
holdout inside the training data (the 16 Nov morning A photo session), never on validation.
Scores both regimes (K: known locations, N: validation-point photos removed), with a split-half check
and an attempt-level bootstrap CI. Writes runs/fusion/heading_lookup.csv.
"""

import csv
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from image2gps.model import Dinov2ImageGPSModel
from experiments.main_plus_v4.retrieval_eval import descriptor, haversine_m, load
from experiments.main_plus_v4.retrieval_fusion import regression_predictions
from experiments.main_plus_v4.retrieval_iter2 import point_id

PARTS, BETA, DELTA, K, T, W = ("cls", "gem", "strips"), 0.5, 0.03, 10, 0.005, 0.8
LAMBDAS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)
SEED = 5190
INNER_HOLDOUT = "2026-11-16_sunny_-_morning_A"
REGIMES = {
    "K": ("runs/baseline-repro/checkpoint.pt", "runs/baseline-repro/validation_predictions.csv"),
    "N": ("runs/regression-new-locations/checkpoint.pt", "runs/regression-new-locations/validation_predictions.csv"),
}
BINS = 36
CENTERS = torch.arange(BINS, dtype=torch.float64) * 2 * math.pi / BINS
UNIT = torch.stack((CENTERS.sin(), CENTERS.cos()), dim=1).float()  # (sin, cos) of each bin


def angle_deg(sc):
    sc = np.asarray(sc, dtype=np.float64)
    return np.degrees(np.arctan2(sc[:, 0], sc[:, 1]))


def angle_error(pred, true):
    return np.abs((angle_deg(pred) - angle_deg(true) + 180) % 360 - 180)


def checkpoint_outputs(path, features):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    info = ck["model_info"]
    model = Dinov2ImageGPSModel(config=info["backbone_config"], pooling=info["dino_pooling"],
                                contiguous_pooling=info["contiguous_pooling"], zone_grid=info.get("zone_grid"),
                                zone_refiner_widths=info.get("zone_refiner_widths", (128,)))
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        return model.shared(features[:, :model.hidden_size]), model.predict_embeddings(features)["heading"]


def train_heading(x, sc, kind, photo_weight, epochs, is_photo, eval_x=None, eval_sc=None, eval_epochs=()):
    """MLP on standardized features. kind: 'mse' regresses (sin, cos); 'bins' classifies 36 x 10-degree
    bins with soft (von Mises, ~13 degree) targets and returns the probability-weighted mean direction."""
    torch.manual_seed(SEED)
    mean, std = x.mean(0), x.std(0) + 1e-6
    out_dim = 2 if kind == "mse" else BINS
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(x.shape[1], 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, out_dim))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    xs = (x - mean) / std
    theta = torch.atan2(sc[:, 0], sc[:, 1]).double()
    target = sc if kind == "mse" else torch.softmax(20.0 * torch.cos(CENTERS[None] - theta[:, None]), 1).float()
    weight = torch.where(is_photo, float(photo_weight), 1.0)
    generator = torch.Generator().manual_seed(SEED)

    def predict(z):
        net.eval()
        with torch.no_grad():
            out = net((z - mean) / std)
        net.train()
        return out if kind == "mse" else out.softmax(1) @ UNIT

    history = {}
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(x), generator=generator).split(256):
            out = net(xs[batch])
            per = ((out - target[batch]) ** 2).sum(1) if kind == "mse" else -(target[batch] * out.log_softmax(1)).sum(1)
            loss = (per * weight[batch]).sum() / weight[batch].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch in eval_epochs:
            err = angle_error(predict(eval_x).numpy(), eval_sc.numpy())
            history[epoch] = (float(np.median(err)), float(np.mean(err <= 45)))
    predict.state = (net, mean, std)  # for export
    return predict, history


def main():
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    x_all, sc_all = train["features"].float(), train["heading"].float()
    is_photo = ~train["is_video_frame"]
    sessions = np.array([n.split("/")[1] for n in train["names"]])

    # 1. Choose the heading predictor on an inner holdout inside the training data.
    inner = torch.tensor(sessions == INNER_HOLDOUT)
    print(f"Inner holdout: {int(inner.sum())} training photos from {INNER_HOLDOUT}")
    _, old_head = checkpoint_outputs(REGIMES["K"][0], x_all[inner])
    old_err = angle_error(old_head.numpy(), sc_all[inner].numpy())
    print(f"  existing heading head (seen these photos in training, optimistic): median {np.median(old_err):.1f} deg")
    best = None
    for kind in ("mse", "bins"):
        for photo_weight in (1, 4):
            _, hist = train_heading(x_all[~inner], sc_all[~inner], kind, photo_weight, 60, is_photo[~inner],
                                    x_all[inner], sc_all[inner], (5, 10, 20, 30, 45, 60))
            for epoch, (med, within) in hist.items():
                print(f"  {kind:4s} photo_weight={photo_weight} epochs={epoch:2d}: median {med:5.1f} deg, within 45 {within:.0%}")
                if best is None or med < best[0]:
                    best = (med, kind, photo_weight, epoch)
    _, kind, photo_weight, epochs = best
    print(f"Chosen on the inner holdout: {kind}, photo_weight={photo_weight}, epochs={epochs}")

    # 2. Lookup with a heading bonus, both regimes.
    truth = val["gps"].numpy()
    val_sessions = np.array(["A" if "_A/" in n else "B" for n in val["names"]])
    attempts = np.array(["/".join(n.split("/")[:-1]) for n in val["names"]])
    val_points = {point_id(n) for n in val["names"]}
    at_val_point = torch.tensor([point_id(n) in val_points for n in train["names"]])
    rows = []
    for regime, (ckpt, csv_path) in REGIMES.items():
        keep = ~at_val_point if regime == "N" else torch.ones(len(train["names"]), dtype=torch.bool)
        q_sh, old_q = checkpoint_outputs(ckpt, val["features"])
        d_sh, _ = checkpoint_outputs(ckpt, train["features"][keep])
        predict, _ = train_heading(x_all[keep], sc_all[keep], kind, photo_weight, epochs, is_photo[keep])
        new_q = predict(val["features"].float())
        headings = {"existing head": old_q.double(), "dedicated predictor": new_q.double(),
                    "ORACLE true heading": val["heading"].double()}
        for name in ("existing head", "dedicated predictor"):
            err = angle_error(headings[name].numpy(), val["heading"].numpy())
            print(f"[{regime}] {name}: validation heading error median {np.median(err):.1f} deg, "
                  f"within 45 deg {np.mean(err <= 45):.0%}, within 90 deg {np.mean(err <= 90):.0%}")

        q = F.normalize(torch.cat((descriptor(val["features"], PARTS), BETA * F.normalize(q_sh, dim=1)), 1), dim=1)
        d = F.normalize(torch.cat((descriptor(train["features"][keep], PARTS), BETA * F.normalize(d_sh, dim=1)), 1), dim=1)
        base = (q @ d.T - DELTA * train["is_video_frame"][keep].float()[None, :]).double()
        db_gps, db_head = train["gps"][keep].double(), train["heading"][keep].double()
        reg = regression_predictions(csv_path, val["names"])

        def errors(h, lam):
            top, i = (base + lam * (h @ db_head.T)).topk(K, dim=1)
            lookup = (torch.softmax(top / T, dim=1).unsqueeze(-1) * db_gps[i]).sum(1).numpy()
            return haversine_m(W * lookup + (1 - W) * reg, truth)

        v3 = errors(headings["existing head"], 0.0)
        print(f"[{regime}] lam  " + "  ".join(f"{lam:>17}" for lam in LAMBDAS) + "   (mean, A / B)")
        for name, h in headings.items():
            per_lam = {lam: errors(h, lam) for lam in LAMBDAS}
            cells = []
            for lam, e in per_lam.items():
                a, b = e[val_sessions == "A"].mean(), e[val_sessions == "B"].mean()
                cells.append(f"{e.mean():5.2f} ({a:5.2f}/{b:5.2f})")
                rows.append({"regime": regime, "heading": name, "lambda": lam, "mean": e.mean(), "median": np.median(e),
                             "A": a, "B": b})
            print(f"[{regime}] {name[:20]:20s} " + "  ".join(cells))
            if name.startswith("ORACLE"):
                continue
            # Split-half: choose lam on one session, score the other.
            pick_a = min(LAMBDAS, key=lambda lam: per_lam[lam][val_sessions == "A"].mean())
            pick_b = min(LAMBDAS, key=lambda lam: per_lam[lam][val_sessions == "B"].mean())
            gain_b = per_lam[pick_a][val_sessions == "B"].mean() - v3[val_sessions == "B"].mean()
            gain_a = per_lam[pick_b][val_sessions == "A"].mean() - v3[val_sessions == "A"].mean()
            print(f"      split-half: lam chosen on A = {pick_a} -> B changes {gain_b:+.2f} m; "
                  f"lam chosen on B = {pick_b} -> A changes {gain_a:+.2f} m")
            # Attempt-level bootstrap CI for the best fixed lam vs v3.
            lam_best = min(LAMBDAS[1:], key=lambda lam: per_lam[lam].mean())
            diff = per_lam[lam_best] - v3
            groups = {a: np.flatnonzero(attempts == a) for a in np.unique(attempts)}
            keys = list(groups)
            rng = np.random.default_rng(SEED)
            boots = []
            for _ in range(2000):
                idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
                boots.append(diff[idx].mean())
            lo, hi = np.percentile(boots, [2.5, 97.5])
            print(f"      best lam={lam_best}: {v3.mean():.2f} -> {per_lam[lam_best].mean():.2f} m, change "
                  f"{diff.mean():+.2f} m [95% CI {lo:+.2f}, {hi:+.2f}], better/worse by >1 m: "
                  f"{int((diff < -1).sum())}/{int((diff > 1).sum())}")
    with open("runs/fusion/heading_lookup.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
