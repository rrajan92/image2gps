"""Iteration 2: improve the retrieval half of the blend.

1. Learned whitening from matching pairs (Radenovic, Tolias & Chum, TPAMI 2018): whiten by the
   covariance of descriptor differences between photos of the same place and direction, then rotate
   by PCA of the whitened data.
2. Geo-trained features (Vo, Jacobs & Hays, ICCV 2017): append the trained regression model's
   256-d hidden layer (`shared`) to the DINOv2 descriptor.
3. alpha-weighted query expansion (Radenovic et al.) and database-side augmentation.
4. Confidence-dependent blend weight based on the spatial spread of the top-k neighbours.

All fitted pieces use training-fold data only. Scored on the session-holdout validation set.
"""

import argparse
import re

import numpy as np
import torch
from torch.nn import functional as F

from image2gps.model import Dinov2ImageGPSModel
from experiments.main_plus_v4.retrieval_eval import descriptor, haversine_m, load, summary
from experiments.main_plus_v4.retrieval_fusion import regression_predictions

PARTS = ("cls", "gem", "strips")


def point_id(name):
    m = re.search(r"/(P\d+)/", name)
    return m.group(1) if m else None


def session_of(name):
    return name.split("/")[1]


def knn(q, d, gps, k=10, t=0.005, return_spread=False):
    sims = q @ d.T
    top, idx = sims.topk(k, dim=1)
    w = torch.softmax(top.double() / t, dim=1)
    nb = gps[idx]  # (Q, k, 2) degrees
    pred = (w.unsqueeze(-1) * nb).sum(1)
    if not return_spread:
        return pred.numpy()
    # weighted RMS distance (m) of neighbours from the prediction: how much the neighbours disagree
    dlat = (nb[..., 0] - pred[:, None, 0]) * 111_195.0
    dlon = (nb[..., 1] - pred[:, None, 1]) * 111_195.0 * np.cos(np.radians(39.95))
    spread = torch.sqrt((w * (dlat ** 2 + dlon ** 2)).sum(1))
    return pred.numpy(), spread.numpy(), top[:, 0].numpy()


def matching_pairs(names, headings, max_heading_deg=30.0):
    """Pairs of training photos at the same numbered point, different session, similar heading."""
    points = np.array([point_id(n) for n in names])
    sessions = np.array([session_of(n) for n in names])
    angle = np.degrees(np.arctan2(headings[:, 0], headings[:, 1]))
    pairs = []
    for p in np.unique(points):
        idx = np.flatnonzero(points == p)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                diff = abs((angle[i] - angle[j] + 180) % 360 - 180)
                if sessions[i] != sessions[j] and diff <= max_heading_deg:
                    pairs.append((i, j))
    return np.array(pairs)


def learned_whitening(x, pairs, dims, shrink):
    """Radenovic et al. learned whitening: P = eig(Cd)^T Cs^{-1/2}, with shrinkage on Cs."""
    x = x.double()
    mean = x.mean(0)
    diff = x[pairs[:, 0]] - x[pairs[:, 1]]
    cs = diff.T @ diff / len(diff)
    cs = cs + shrink * torch.trace(cs) / len(cs) * torch.eye(len(cs), dtype=cs.dtype)
    evals, evecs = torch.linalg.eigh(cs)
    p1 = evecs @ torch.diag(evals.clamp_min(1e-12) ** -0.5) @ evecs.T
    xw = (x - mean) @ p1.T
    cd = xw.T @ xw / len(xw)
    evals_d, evecs_d = torch.linalg.eigh(cd)
    order = torch.argsort(evals_d, descending=True)[:dims]
    projection = evecs_d[:, order].T @ p1  # (dims, D)
    return mean, projection


def apply_whitening(x, mean, projection):
    return F.normalize(((x.double() - mean) @ projection.T).float(), dim=1)


def regression_hidden(checkpoint_path, features):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    info = ck["model_info"]
    model = Dinov2ImageGPSModel(config=info["backbone_config"], pooling=info["dino_pooling"],
                                contiguous_pooling=info["contiguous_pooling"], zone_grid=info.get("zone_grid"),
                                zone_refiner_widths=info.get("zone_refiner_widths", (128,)))
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        shared = model.shared(features[:, :model.hidden_size])
        gem = features[:, 5 * model.hidden_size:]
        logits = model.zone_classifier(torch.cat((shared, gem), dim=1))
    return shared, logits.softmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/baseline-repro/checkpoint.pt")
    parser.add_argument("--regression", default="runs/baseline-repro/validation_predictions.csv")
    args = parser.parse_args()
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    photos = ~train["is_video_frame"]
    names = [n for n, p in zip(train["names"], photos.tolist()) if p]
    gps, truth = train["gps"][photos], val["gps"].numpy()
    reg = regression_predictions(args.regression, val["names"])
    sessions = np.array(["A" if "_A/" in n else "B" for n in val["names"]])

    def report(label, pred):
        e_ret = haversine_m(pred, truth)
        e_bl = haversine_m(0.7 * pred + 0.3 * reg, truth)
        print(f"{label:58s} retrieval {e_ret.mean():6.2f} (med {np.median(e_ret):5.2f}) | blend0.7 "
              f"{e_bl.mean():6.2f} med {np.median(e_bl):5.2f} p90 {np.percentile(e_bl, 90):6.2f} "
              f"(A {e_bl[sessions == 'A'].mean():5.2f} B {e_bl[sessions == 'B'].mean():5.2f})", flush=True)
        return e_bl

    qd, dd = descriptor(val["features"], PARTS), descriptor(train["features"][photos], PARTS)
    report("baseline (iteration 1)", knn(qd, dd, gps))

    # 1. Learned whitening.
    pairs = matching_pairs(names, train["heading"][photos].numpy())
    print(f"matching pairs: {len(pairs)}")
    for shrink in (0.1, 0.3, 1.0):
        for dims in (128, 256, 512, 1024):
            mean, proj = learned_whitening(dd, pairs, dims, shrink)
            qw, dw = apply_whitening(qd, mean, proj), apply_whitening(dd, mean, proj)
            for t in (0.01, 0.02, 0.04):
                report(f"learned whitening shrink={shrink} dims={dims} T={t}", knn(qw, dw, gps, 10, t))

    # 2. Geo-trained hidden features from the regression model.
    q_sh, q_z = regression_hidden(args.checkpoint, val["features"])
    d_sh, d_z = regression_hidden(args.checkpoint, train["features"][photos])
    for beta in (0.25, 0.5, 1.0):
        q2 = F.normalize(torch.cat((qd, beta * F.normalize(q_sh, dim=1)), 1), dim=1)
        d2 = F.normalize(torch.cat((dd, beta * F.normalize(d_sh, dim=1)), 1), dim=1)
        for t in (0.005, 0.01):
            report(f"DINO + {beta} x regression hidden (256) T={t}", knn(q2, d2, gps, 10, t))
    report("regression hidden alone T=0.01", knn(F.normalize(q_sh, dim=1), F.normalize(d_sh, dim=1), gps, 10, 0.01))

    # 3. alpha-QE and DBA.
    sims = qd @ dd.T
    for n in (1, 2, 3, 5):
        top, idx = sims.topk(n, dim=1)
        q3 = F.normalize(qd + (top.clamp_min(0) ** 3).unsqueeze(-1).mul(dd[idx]).sum(1), dim=1)
        report(f"alpha-QE n={n} alpha=3", knn(q3, dd, gps))
    dsims = dd @ dd.T
    dsims.fill_diagonal_(-2)
    for n in (1, 2):
        top, idx = dsims.topk(n, dim=1)
        d3 = F.normalize(dd + (top.clamp_min(0) ** 3).unsqueeze(-1).mul(dd[idx]).sum(1), dim=1)
        report(f"DBA n={n} alpha=3", knn(qd, d3, gps))

    # 4. Confidence-dependent blend weight from neighbour spread.
    pred, spread, top1 = knn(qd, dd, gps, return_spread=True)
    e_ret, e_reg = haversine_m(pred, truth), haversine_m(reg, truth)
    print(f"neighbour spread quantiles (m): {np.round(np.quantile(spread, [.25, .5, .75, .9]), 1)}; "
          f"corr(spread, retrieval error) = {np.corrcoef(spread, e_ret)[0, 1]:.2f}")
    best = None
    for tau in np.quantile(spread, [0.5, 0.6, 0.7, 0.8, 0.9]):
        for w_lo in (0.3, 0.5):
            w = np.where(spread <= tau, 0.85, w_lo)[:, None]
            e = haversine_m(w * pred + (1 - w) * reg, truth)
            print(f"  spread gate tau={tau:5.1f} m: w=0.85 below, {w_lo} above -> {e.mean():.2f} "
                  f"(A {e[sessions == 'A'].mean():.2f} B {e[sessions == 'B'].mean():.2f})")


if __name__ == "__main__":
    main()
