"""Small retrieval variants on the photo database: neighbour-cluster averaging and PCA whitening."""

import numpy as np
import torch
from torch.nn import functional as F

from scripts.retrieval_eval import PARTS, descriptor, haversine_m, load, summary


def weighted(sims, gps, k, t):
    top, idx = sims.topk(k, dim=1)
    w = torch.softmax(top.double() / t, dim=1)
    return (w.unsqueeze(-1) * gps[idx]).sum(1).numpy(), top, idx


def cluster_mean(sims, gps, k, t, radius_m):
    """Average only the top-k neighbours within radius_m of the best match (mode seeking)."""
    top, idx = sims.topk(k, dim=1)
    nb = gps[idx].numpy()  # (Q, k, 2)
    out = np.empty((len(nb), 2))
    for i in range(len(nb)):
        d = haversine_m(np.repeat(nb[i, :1], k, 0), nb[i])
        keep = d <= radius_m
        w = torch.softmax(top[i][torch.from_numpy(keep)].double() / t, 0).numpy()
        out[i] = (w[:, None] * nb[i][keep]).sum(0)
    return out


def main():
    train, val = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    photos = ~train["is_video_frame"]
    gps, truth = train["gps"][photos], val["gps"].numpy()
    parts = ("cls", "gem", "strips")
    q, d = descriptor(val["features"], parts), descriptor(train["features"][photos], parts)
    sims = q @ d.T
    base = haversine_m(weighted(sims, gps, 10, 0.005)[0], truth)
    print(f"baseline photos cls+gem+strips k=10 T=0.005: {summary(base)}")
    for k in (10, 20):
        for r in (10, 20, 40):
            for t in (0.005, 0.02):
                e = haversine_m(cluster_mean(sims, gps, k, t, r), truth)
                print(f"cluster k={k} r={r} T={t}: {summary(e)}")

    # Strips normalized as four separate parts.
    def desc4(f):
        pieces = [F.normalize(f[:, PARTS[p]].float(), dim=1) for p in ("cls", "gem")]
        pieces += [F.normalize(f[:, 384 * (1 + j):384 * (2 + j)].float(), dim=1) for j in range(4)]
        return F.normalize(torch.cat(pieces, 1), dim=1)
    s4 = desc4(val["features"]) @ desc4(train["features"][photos]).T
    for t in (0.005, 0.01):
        print(f"per-strip normalization T={t}: {summary(haversine_m(weighted(s4, gps, 10, t)[0], truth))}")

    # PCA whitening fitted on the whole training database (photos + video), no labels.
    allfeat = descriptor(train["features"], parts).double()
    mean = allfeat.mean(0)
    u, s, v = torch.linalg.svd(allfeat - mean, full_matrices=False)
    for dims in (128, 256, 512):
        proj = v[:dims].T / (s[:dims] / np.sqrt(len(allfeat)))
        w = lambda x: F.normalize(((x.double() - mean) @ proj).float(), dim=1)
        sw = w(q) @ w(d).T
        for t in (0.01, 0.02, 0.05):
            print(f"PCA-whiten {dims}d T={t}: {summary(haversine_m(weighted(sw, gps, 10, t)[0], truth))}")


if __name__ == "__main__":
    main()
