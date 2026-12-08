"""Leave-one-round-out cross-validation of v4 (v3 lookup + regression blend + heading bonus).

Five folds, one per photo-collection round. Each fold retrains, on the other four rounds plus every video
frame and never on the held-out round:
  * the regression model (current config: DINOv2-S gem-strips, soft 40 m zones, zone weight 0.25, heading
    weight 0.05, 20 m interleaved batches, square-root cell balancing, seed 5190). It always keeps the
    final epoch (20), so the held-out round never picks a checkpoint;
  * v4's separate heading predictor (experiments/main_plus_v4/heading_lookup.py settings: 36 bins, photos x4, 60 epochs);
  * the lookup album.
The held-out round's photos are then scored. Each fold has three versions:

  K (known spots):  training keeps the other rounds' photos of the held-out round's points.
  N (new point):    training drops every photo taken at those points. Routes A and B interleave, so the
                    other route's photos are still ~10 m away (median). Video frames are kept.
  F (far, 25 m):    training drops every photo within 25 m of any held-out photo: an area we never
                    photographed. Almost no photos survive, so this is "video coverage only".

Then it runs the ablations, the one-at-a-time sensitivity sweeps, distance-threshold accuracy, a nested
tuning-optimism check and attempt-level bootstrap CIs, all around v4. CSVs go to runs/cv-rounds/.
Plots are made by scripts/cv_rounds_plots.py.

  python -m experiments.main_plus_v4.cv_rounds --check   # verify the harness against runs/baseline-repro (v3 17.60, v4 16.24 m)
  python -m experiments.main_plus_v4.cv_rounds           # train the 15 fold models + heading predictors (cached), then analyse
"""

import argparse
import csv
import itertools
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from image2gps.data import GPSFrame, ImageGPSDataset, read_manifest, split_training
from image2gps.features import cached_loader
from image2gps.location_batches import location_batches
from image2gps.model import Dinov2ImageGPSModel
from image2gps.train import run_epoch
from image2gps.zones import make_zone_grid
from experiments.main_plus_v4.retrieval_eval import haversine_m, load

DATA = Path("data/processed-session-holdout")
BANK = Path("data/.cv-features/bank.pt")
OUT = Path("runs/cv-rounds")
SEED = 5190
HIDDEN = 384
EPOCHS = 20
SPANS = {"cls": slice(0, HIDDEN), "strips": slice(HIDDEN, 5 * HIDDEN), "gem": slice(5 * HIDDEN, 6 * HIDDEN)}
PARTS = ("cls", "gem", "strips")
V3 = {"w": 0.8, "beta": 0.5, "delta": 0.03, "k": 10, "T": 0.005, "parts": PARTS, "album": "all",
      "lam": 0.0, "heading": "dedicated"}
V4 = {**V3, "lam": 0.03}
REF = V4  # every study is centred on v4
ROUNDS = (
    "2026-11-10_sunny_-_mid_afternoon_A",
    "2026-11-12_rainy_-_evening_B",
    "2026-11-14_cloudy-evening_A",
    "2026-11-16_sunny_-_morning_A",
    "2026-11-19_sunny-afternoon_B",
)
SHORT = dict(zip(ROUNDS, ("11-10 sunny mid-afternoon A", "11-12 rainy evening B", "11-14 cloudy evening A",
                          "11-16 sunny morning A", "11-19 sunny afternoon B")))
# v3/v4 lookup settings (w, beta, delta, k, T, lambda) were picked on the two validation rounds; the heading
# predictor's settings on an inner holdout of the 11-16 round. Only 11-10 and 11-12 were never used.
TUNED_ON = ("2026-11-14_cloudy-evening_A", "2026-11-19_sunny-afternoon_B", "2026-11-16_sunny_-_morning_A")
THRESHOLDS = (5, 10, 25, 50, 100)
REGIMES = ("K", "N", "F")
BUFFER_M = 25.0
TRAIN_ARGS = SimpleNamespace(
    batch_size=16, seed=SEED, training_seed=SEED, feature_cache_dir=Path("data/.dino-features"),
    batch_grid_size_m=20.0, location_balance_exponent=0.5, video_view_cap=None, workers=0,
)


def point_id(name):
    match = re.search(r"/(P\d+)/", name)
    return match.group(1) if match else None


def photo_round(name):
    return name.split("/")[1] if "/attempt_" in name else None


def attempt_of(name):
    return "/".join(name.split("/")[:-1])


# ----------------------------------------------------------------------------------------------------
# Feature bank: 3 cached views (clean + 2 colour-jittered) for all 6,507 labelled images
# ----------------------------------------------------------------------------------------------------

def manifest_samples():
    samples = read_manifest(DATA / "train.csv", require_heading=True, image_root=DATA)
    training, validation = split_training(samples, 0.2, 5.0, SEED)
    return training, validation


def build_bank():
    if BANK.is_file():
        return torch.load(BANK, weights_only=False)
    training, validation = manifest_samples()
    tr, va = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    if tr["names"] != [s.name for s in training] or va["names"] != [s.name for s in validation]:
        raise ValueError("The retrieval feature cache is not in manifest order.")
    cache = None
    for path in sorted(Path("data/.dino-features").glob("training-*.pt")):
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(tensor.shape) == (3, len(training), 6 * HIDDEN):
            cache = tensor
            break
    if cache is None:
        raise FileNotFoundError("No 3-view trainer cache for the session-holdout training split.")
    diff = (cache[0] - tr["features"]).abs().max().item()
    print(f"Trainer clean view vs retrieval features: max |diff| {diff:.1e}", flush=True)
    if diff > 1e-4:
        raise ValueError("The trainer cache and the retrieval cache disagree.")

    # The trainer cached two colour-jittered views per training image; the 584 validation photos only
    # have a clean view. Encode two jittered views for them with the trainer's own transform.
    model = Dinov2ImageGPSModel(pooling="gem-strips").eval()
    dataset = ImageGPSDataset(validation, GPSFrame(0.0, 0.0, 1.0), augment=True)
    views = [va["features"]]
    start = time.time()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(SEED)
        for view in range(2):
            loader = DataLoader(dataset, batch_size=32, num_workers=6, shuffle=False,
                                generator=torch.Generator().manual_seed(SEED + view))
            views.append(torch.cat([model.encode(batch["image"]) for batch in loader]))
            print(f"Encoded jittered view {view + 1}/2 of {len(dataset)} validation photos "
                  f"({time.time() - start:.0f} s)", flush=True)
    bank = {
        "names": tr["names"] + va["names"],
        "gps": torch.cat((tr["gps"], va["gps"])).double(),
        "is_video": torch.cat((tr["is_video_frame"], va["is_video_frame"])),
        "views": torch.cat((cache, torch.stack(views)), dim=1).contiguous(),
    }
    BANK.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, BANK)
    return bank


def make_folds(bank):
    names = bank["names"]
    rounds = [photo_round(n) for n in names]
    points = [point_id(n) for n in names]
    if set(filter(None, rounds)) != set(ROUNDS):
        raise ValueError(f"Unexpected photo rounds: {sorted(set(filter(None, rounds)))}")
    folds = {}
    for r in ROUNDS:
        query = np.array([i for i, x in enumerate(rounds) if x == r])
        held = {points[i] for i in query}
        known = np.array([i for i, x in enumerate(rounds) if x != r])
        new = np.array([i for i in known if rounds[i] is None or points[i] not in held])
        near = nearest_m(bank["gps"][known].numpy(), bank["gps"][query].numpy()) <= BUFFER_M
        far = np.array([i for i, close in zip(known, near) if rounds[i] is None or not close])
        folds[r, "K"], folds[r, "N"], folds[r, "F"] = (known, query), (new, query), (far, query)
    return folds


def nearest_m(points, targets):
    """Distance (m) from each point to its nearest target."""
    a, b = np.radians(points)[:, None, :], np.radians(targets)[None]
    h = (np.sin((b[..., 0] - a[..., 0]) / 2) ** 2
         + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((b[..., 1] - a[..., 1]) / 2) ** 2)
    return (2 * 6_371_008.8 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))).min(1)


# ----------------------------------------------------------------------------------------------------
# Regression retrain for one fold (the trainer's fit() loop on cached embeddings, final epoch kept)
# ----------------------------------------------------------------------------------------------------

def train_fold(samples, bank, train_idx, query_idx):
    args, device = TRAIN_ARGS, torch.device("cpu")
    training = [samples[i] for i in train_idx]
    validation = [samples[i] for i in query_idx]
    torch.manual_seed(args.training_seed)
    gps_frame = GPSFrame.fit(training)
    zone_grid = make_zone_grid(training, gps_frame, 40.0, mode="soft")
    model = Dinov2ImageGPSModel(pooling="gem-strips", zone_grid=zone_grid, zone_refiner_widths=(128,))
    heads = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": heads, "lr": 1e-3}], lr=1e-3, weight_decay=1e-3)
    train_loader = cached_loader(ImageGPSDataset(training, gps_frame), bank["views"][:, train_idx], args,
                                 training=True)
    val_loader = cached_loader(ImageGPSDataset(validation, gps_frame), bank["views"][:1, query_idx], args,
                               training=False)
    train_loader = location_batches(train_loader, training, gps_frame, args)
    curve = []
    for epoch in range(1, EPOCHS + 1):
        run_epoch(model, train_loader, gps_frame, device, heading_weight=0.05, supervised=True,
                  optimizer=optimizer, zone_weight=0.25)
        metrics, rows = run_epoch(model, val_loader, gps_frame, device, heading_weight=0.05, supervised=True,
                                  zone_weight=0.25)
        curve.append(metrics["location_mean_m"])
    model.eval()
    with torch.no_grad():
        hidden = model.shared(bank["views"][0][:, :HIDDEN])
    by_name = {r["image"]: (r["predicted_latitude"], r["predicted_longitude"]) for r in rows}
    reg = np.array([by_name[s.name] for s in validation], dtype=np.float64)
    heads_state = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    return {"reg": reg, "hidden": hidden, "curve": curve, "state": heads_state,
            "train_idx": train_idx, "query_idx": query_idx}


def attach_headings(bank):
    tr, va = load("data/.retrieval-features", "train"), load("data/.retrieval-features", "validation")
    if tr["names"] + va["names"] != bank["names"]:
        raise ValueError("Bank order differs from the retrieval feature cache.")
    bank["heading"] = torch.cat((tr["heading"], va["heading"])).double()  # recorded compass (sin, cos)


def heading_fold(bank, samples, out):
    """v4's dedicated heading predictor retrained on this fold's training images, plus the fold regression
    model's own (joint) heading head, both evaluated on the held-out photos."""
    from experiments.main_plus_v4.heading_lookup import train_heading
    d, q = np.asarray(out["train_idx"]), np.asarray(out["query_idx"])
    clean = bank["views"][0].float()
    predict, _ = train_heading(clean[d], bank["heading"][d].float(), "bins", 4, 60, ~bank["is_video"][d])
    dedicated = predict(clean[q]).double()
    training = [samples[i] for i in d]
    gps_frame = GPSFrame.fit(training)
    model = Dinov2ImageGPSModel(pooling="gem-strips", zone_refiner_widths=(128,),
                                zone_grid=make_zone_grid(training, gps_frame, 40.0, mode="soft"))
    missing, unexpected = model.load_state_dict(out["state"], strict=False)
    if unexpected or any(not k.startswith("backbone.") for k in missing):
        raise ValueError("Fold regression heads did not load")
    model.eval()
    with torch.no_grad():
        joint = model.predict_embeddings(clean[q])["heading"].double()
    return {"dedicated": dedicated, "joint": joint}


# ----------------------------------------------------------------------------------------------------
# Lookup + blend on cached fold outputs
# ----------------------------------------------------------------------------------------------------

class Lookup:
    def __init__(self, bank):
        clean = bank["views"][0].float()
        self.part = {p: F.normalize(clean[:, s], dim=1) for p, s in SPANS.items()}
        self.bases = {}
        self.gps = bank["gps"].double()
        self.truth = self.gps.numpy()
        self.video = bank["is_video"].bool()
        self.names = bank["names"]
        self.heading = bank["heading"].double()
        self.sim_cache = {}

    def base(self, parts):
        if parts not in self.bases:
            self.bases[parts] = F.normalize(torch.cat([self.part[p] for p in parts], dim=1), dim=1)
        return self.bases[parts]

    def fingerprint(self, fold, parts, beta):
        if not parts:
            return fold["hidden_n"]
        if beta == 0:
            return self.base(parts)
        return F.normalize(torch.cat((self.base(parts), beta * fold["hidden_n"]), dim=1), dim=1)

    def sims(self, fold, parts, beta):
        key = (fold["key"], parts, beta)
        if key in self.sim_cache:
            return self.sim_cache[key]
        x = self.fingerprint(fold, parts, beta)
        s = (x[fold["q"]] @ x[fold["d"]].T).double()
        if (parts, beta) == (REF["parts"], REF["beta"]):
            self.sim_cache[key] = s
        return s

    def album_cols(self, fold, album):
        video = self.video[fold["d"]]
        if album == "all":
            return None
        if album == "photos":
            return torch.nonzero(~video).squeeze(1)
        if album == "video":
            return torch.nonzero(video).squeeze(1)
        if album == "thin2":
            return fold["thin2"]
        raise ValueError(album)

    def predict(self, fold, cfg):
        c = {**REF, **cfg}
        s = self.sims(fold, c["parts"], c["beta"])
        d = torch.as_tensor(fold["d"])
        cols = self.album_cols(fold, c["album"])
        if cols is not None:
            s, d = s[:, cols], d[cols]
        vid = self.video[d]
        available = int((~vid).sum()) if c["delta"] == float("inf") else len(d)
        if available < c["k"]:  # e.g. a photos-only album where the buffer removed every photo
            return None
        if c["delta"] == float("inf"):
            s = s.masked_fill(vid[None, :], -torch.inf)
        elif c["delta"]:
            s = s - c["delta"] * vid.double()[None, :]
        if c["lam"]:
            s = s + c["lam"] * (self.query_heading(fold, c["heading"]) @ self.heading[d].T)
        top, idx = s.topk(c["k"], dim=1)
        if c["T"] is None:
            weights = torch.full_like(top, 1.0 / c["k"])
        else:
            weights = torch.softmax(top / c["T"], dim=1)
        lookup = (weights.unsqueeze(-1) * self.gps[d[idx]]).sum(1).numpy()
        pred = c["w"] * lookup + (1 - c["w"]) * fold["reg"]
        return pred, lookup, d[idx[:, 0]].numpy()

    def query_heading(self, fold, source):
        return self.heading[fold["q"]] if source == "oracle" else fold["head"][source]

    def errors(self, fold, cfg):
        out = self.predict(fold, cfg)
        if out is None:
            return np.full(len(fold["q"]), np.nan)
        return haversine_m(out[0], self.truth[fold["q"]])


def thin_album(bank, d, per_cell=2, cell_m=10.0):
    gps = bank["gps"][d].numpy()
    frame = GPSFrame(*gps.mean(0), 1.0)
    rng = np.random.default_rng(SEED)
    cells, keep = {}, []
    for j in rng.permutation(len(d)):
        east, north = frame.encode(tuple(gps[j]))
        cell = cells.setdefault((int(east // cell_m), int(north // cell_m)), [])
        if len(cell) < per_cell:
            cell.append(j)
            keep.append(j)
    return torch.as_tensor(sorted(keep))


def stats(e):
    if np.isnan(e).any():
        return {"n": len(e), **{key: np.nan for key in ("mean_m", "median_m", "p90_m")},
                **{f"acc_{t}m_pct": np.nan for t in THRESHOLDS}}
    out = {"n": len(e), "mean_m": float(np.mean(e)), "median_m": float(np.median(e)),
           "p90_m": float(np.percentile(e, 90))}
    for t in THRESHOLDS:
        out[f"acc_{t}m_pct"] = float(100 * np.mean(e <= t))
    return out


def cluster_ci(values, clusters, n=2000):
    """95% bootstrap CI of the mean, resampling whole photo attempts."""
    _, inverse = np.unique(clusters, return_inverse=True)
    sums, counts = np.bincount(inverse, weights=values), np.bincount(inverse)
    draws = np.random.default_rng(SEED).integers(0, len(sums), (n, len(sums)))
    boots = sums[draws].sum(1) / counts[draws].sum(1)
    return np.percentile(boots, [2.5, 97.5])


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rounded(row):
    return {k: (round(v, 3) if isinstance(v, float) and k != "value" else v) for k, v in row.items()}


# ----------------------------------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------------------------------

INF = float("inf")
VARIANTS = [
    ("v4 (full)", {}),
    ("v3: no heading bonus (lambda = 0)", {"lam": 0.0}),
    ("Smaller heading bonus (lambda = 0.01)", {"lam": 0.01}),
    ("Heading from the joint model's own head", {"heading": "joint"}),
    ("True compass heading (upper bound, not usable)", {"heading": "oracle"}),
    ("Regression only (w = 0)", {"w": 0.0}),
    ("Lookup only (w = 1)", {"w": 1.0}),
    ("No shared projection (beta = 0)", {"beta": 0.0}),
    ("Fingerprint without strips", {"parts": ("cls", "gem")}),
    ("Fingerprint without GeM", {"parts": ("cls", "strips")}),
    ("Fingerprint CLS only", {"parts": ("cls",)}),
    ("Fingerprint shared projection only (no DINOv2)", {"parts": ()}),
    ("Photos-only album", {"album": "photos"}),
    ("Video-only album", {"album": "video"}),
    ("No video handicap (delta = 0)", {"delta": 0.0}),
    ("Plain average of top 10 (no similarity weights)", {"T": None}),
    ("Top-1 match only (k = 1)", {"k": 1}),
    ("Thinned album (<= 2 images per 10 m cell)", {"album": "thin2"}),
    ("Iteration 1: DINOv2-only lookup, photos, w = 0.7", {"beta": 0.0, "album": "photos", "w": 0.7, "lam": 0.0}),
]
SWEEPS = {
    "w": [round(x, 1) for x in np.arange(0, 1.01, 0.1)],
    "delta": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1],
    "beta": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    "lam": [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1],
    "k": [1, 2, 3, 5, 7, 10, 15, 20, 30, 50],
    "T": [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.02, 0.03, 0.05, None],
}
NESTED_GRID = {
    "w": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "delta": [0.0, 0.01, 0.02, 0.03, 0.05, 0.08],
    "beta": [0.0, 0.25, 0.5, 0.75, 1.0],
    "lam": [0.0, 0.01, 0.02, 0.03, 0.05],
    "T": [0.002, 0.005, 0.01, 0.02],
    "k": [5, 10, 20],
}
HEADLINE = (("Regression only", {"w": 0.0}), ("Lookup only (v4 lookup)", {"w": 1.0}),
            ("Iteration 1 (DINOv2 lookup, photos, w = 0.7)", {"beta": 0.0, "album": "photos", "w": 0.7, "lam": 0.0}),
            ("v3", {"lam": 0.0}), ("v4", {}))


def angle_error(pred, true):
    a = np.degrees(np.arctan2(pred[:, 0], pred[:, 1]))
    b = np.degrees(np.arctan2(true[:, 0], true[:, 1]))
    return np.abs((a - b + 180) % 360 - 180)


def nested_selection(look, folds, regime):
    """For each held-out round, pick the joint setting that is best on the other 4 rounds' out-of-fold
    errors and score it on the held-out round."""
    keys = list(NESTED_GRID)
    configs = list(itertools.product(*NESTED_GRID.values()))
    index = {c: i for i, c in enumerate(configs)}
    sums = np.zeros((len(configs), len(ROUNDS)))
    counts = np.array([len(folds[r, regime]["q"]) for r in ROUNDS], dtype=float)
    for fi, r in enumerate(ROUNDS):
        f = folds[r, regime]
        truth = look.truth[f["q"]]
        d = torch.as_tensor(f["d"])
        vid = look.video[d].double()[None, :]
        bonus = f["head"]["dedicated"] @ look.heading[d].T
        gps_d = look.gps[d]
        for beta in NESTED_GRID["beta"]:
            s = look.sims(f, PARTS, beta)
            for delta, lam in itertools.product(NESTED_GRID["delta"], NESTED_GRID["lam"]):
                top, idx = (s - delta * vid + lam * bonus).topk(max(NESTED_GRID["k"]), dim=1)
                nb = gps_d[idx]
                for k, T in itertools.product(NESTED_GRID["k"], NESTED_GRID["T"]):
                    lookup = (torch.softmax(top[:, :k] / T, dim=1).unsqueeze(-1) * nb[:, :k]).sum(1).numpy()
                    for w in NESTED_GRID["w"]:
                        cfg = {"w": w, "delta": delta, "beta": beta, "lam": lam, "T": T, "k": k}
                        e = haversine_m(w * lookup + (1 - w) * f["reg"], truth)
                        sums[index[tuple(cfg[key] for key in keys)], fi] = e.sum()
    total = sums.sum(1) / counts.sum()
    ref = {name: index[tuple(cfg[key] for key in keys)] for name, cfg in (("v3", V3), ("v4", V4))}
    rows, nested_sum = [], 0.0
    for fi, r in enumerate(ROUNDS):
        other = [j for j in range(len(ROUNDS)) if j != fi]
        pick = int(np.argmin(sums[:, other].sum(1) / counts[other].sum()))
        nested_sum += sums[pick, fi]
        rows.append(rounded({
            "regime": regime, "held_out_round": SHORT[r],
            **{f"picked_{key}": configs[pick][j] for j, key in enumerate(keys)},
            "picked_score_on_held_out_m": float(sums[pick, fi] / counts[fi]),
            "v4_score_on_held_out_m": float(sums[ref["v4"], fi] / counts[fi]),
        }))
    best = int(np.argmin(total))
    summary = {
        "v4_fixed_m": float(total[ref["v4"]]), "v3_fixed_m": float(total[ref["v3"]]),
        "nested_selection_m": float(nested_sum / counts.sum()),
        "in_sample_best_m": float(total[best]), "in_sample_best_setting": dict(zip(keys, configs[best])),
        "grid_size": len(configs),
    }
    return rows, summary


def analyse(bank, outputs, headings):
    OUT.mkdir(parents=True, exist_ok=True)
    look = Lookup(bank)
    names = bank["names"]
    folds = {}
    for (r, regime), o in outputs.items():
        d = np.asarray(o["train_idx"])
        folds[r, regime] = {
            "key": (r, regime), "q": np.asarray(o["query_idx"]), "d": d, "reg": o["reg"],
            "hidden_n": F.normalize(o["hidden"].float(), dim=1), "thin2": thin_album(bank, d), "curve": o["curve"],
            "head": headings[r, regime],
        }
    query_names = {r: [names[i] for i in folds[r, "K"]["q"]] for r in ROUNDS}
    clusters = np.array([attempt_of(n) for r in ROUNDS for n in query_names[r]])
    fold_of = np.concatenate([[r] * len(query_names[r]) for r in ROUNDS])
    untouched = ~np.isin(fold_of, TUNED_ON)

    def run(regime, cfg):
        return {r: look.errors(folds[r, regime], cfg) for r in ROUNDS}

    def pooled(per_round):
        return np.concatenate([per_round[r] for r in ROUNDS])

    def per_round_cols(per_round):
        cols = {f"mean_{SHORT[r]}": float(per_round[r].mean()) for r in ROUNDS}
        cols["mean_untouched_rounds_11-10_11-12"] = float(pooled(per_round)[untouched].mean())
        return cols

    t0 = time.time()
    ref_err = {regime: run(regime, {}) for regime in REGIMES}

    # 1. Ablation table: one change to v4 at a time.
    rows = []
    for regime in REGIMES:
        ref = pooled(ref_err[regime])
        for label, cfg in VARIANTS:
            e = pooled(per := run(regime, cfg))
            diff = e - ref
            if label == "v4 (full)":
                lo, hi = 0.0, 0.0
            elif np.isnan(diff).any():
                lo, hi = np.nan, np.nan
            else:
                lo, hi = cluster_ci(diff, clusters)
            rows.append(rounded({
                "regime": regime, "variant": label, **stats(e),
                "delta_vs_v4_m": float(diff.mean()), "delta_ci_lo": float(lo), "delta_ci_hi": float(hi),
                "better_gt1m": int((diff < -1).sum()), "worse_gt1m": int((diff > 1).sum()),
                **per_round_cols(per),
            }))
    write_csv(OUT / "ablation.csv", rows)
    print(f"ablation done ({time.time() - t0:.0f} s)", flush=True)

    # 2. One-at-a-time sensitivity sweeps around v4.
    sweep_rows = []
    for param, values in SWEEPS.items():
        for value in values:
            for regime in REGIMES:
                per = run(regime, {param: value})
                sweep_rows.append(rounded({
                    "param": param, "value": "uniform" if value is None else value, "regime": regime,
                    "is_v4": value == REF[param], **stats(pooled(per)), **per_round_cols(per),
                }))
    for regime in REGIMES:  # photos-only album = delta -> infinity
        per = run(regime, {"album": "photos"})
        sweep_rows.append(rounded({"param": "delta", "value": "inf (photos only)", "regime": regime,
                                   "is_v4": False, **stats(pooled(per)), **per_round_cols(per)}))
    write_csv(OUT / "sweeps.csv", sweep_rows)
    print(f"sweeps done ({time.time() - t0:.0f} s)", flush=True)

    # 3. Per-fold table. regression_best_epoch shows how much picking the regression checkpoint on the
    #    held-out round (the trainer's default) would have flattered it.
    fold_rows = []
    for regime in REGIMES:
        reg_err, look_err, v3_err = run(regime, {"w": 0.0}), run(regime, {"w": 1.0}), run(regime, {"lam": 0.0})
        for r in ROUNDS:
            f = folds[r, regime]
            video_in_album = int(look.video[f["d"]].sum())
            truth_head = look.heading[f["q"]].numpy()
            fold_rows.append(rounded({
                "regime": regime, "held_out_round": SHORT[r], "used_for_tuning": r in TUNED_ON,
                "queries": len(f["q"]), "album_photos": len(f["d"]) - video_in_album, "album_video": video_in_album,
                "regression_mean_m": float(reg_err[r].mean()),
                "regression_best_epoch_m_if_selected_on_heldout": float(min(f["curve"])),
                "regression_best_epoch": int(np.argmin(f["curve"]) + 1),
                "lookup_only_mean_m": float(look_err[r].mean()),
                "v3_mean_m": float(v3_err[r].mean()),
                "v4_mean_m": float(ref_err[regime][r].mean()), "v4_median_m": float(np.median(ref_err[regime][r])),
                "v4_p90_m": float(np.percentile(ref_err[regime][r], 90)),
                "heading_median_deg_dedicated": float(np.median(angle_error(f["head"]["dedicated"].numpy(), truth_head))),
                "heading_median_deg_joint_head": float(np.median(angle_error(f["head"]["joint"].numpy(), truth_head))),
            }))
    write_csv(OUT / "per_fold.csv", fold_rows)

    # 4. Distance-threshold accuracy for the headline models.
    acc_rows = [rounded({"regime": regime, "model": label, **stats(pooled(run(regime, cfg)))})
                for regime in REGIMES for label, cfg in HEADLINE]
    write_csv(OUT / "accuracy.csv", acc_rows)

    # 5. Per-image predictions (CDF plots, qualitative figure).
    image_rows = []
    for regime in REGIMES:
        for r in ROUNDS:
            f = folds[r, regime]
            pred, lookup, top1 = look.predict(f, {})
            truth = look.truth[f["q"]]
            e_v4, e_look, e_reg = (haversine_m(x, truth) for x in (pred, lookup, f["reg"]))
            e_v3 = look.errors(f, {"lam": 0.0})
            e_top1 = haversine_m(look.truth[top1], truth)
            head_err = angle_error(f["head"]["dedicated"].numpy(), look.heading[f["q"]].numpy())
            for j, i in enumerate(f["q"]):
                image_rows.append({
                    "regime": regime, "round": SHORT[r], "image": names[i], "attempt": attempt_of(names[i]),
                    "latitude": truth[j, 0], "longitude": truth[j, 1],
                    "v4_lat": pred[j, 0], "v4_lon": pred[j, 1], "v4_error_m": e_v4[j], "v3_error_m": e_v3[j],
                    "lookup_error_m": e_look[j], "regression_error_m": e_reg[j],
                    "heading_error_deg": head_err[j],
                    "top1_image": names[top1[j]], "top1_is_video": bool(look.video[top1[j]]),
                    "top1_distance_m": e_top1[j],
                })
    write_csv(OUT / "per_image.csv", image_rows)

    # 6. Tuning optimism (nested selection over the 5 folds, joint 6-parameter grid).
    nested_rows, summary_nested = [], {}
    for regime in REGIMES:
        rows_r, summary_nested[regime] = nested_selection(look, folds, regime)
        nested_rows += rows_r
        print(f"nested {regime}: {summary_nested[regime]} ({time.time() - t0:.0f} s)", flush=True)
    write_csv(OUT / "nested_selection.csv", nested_rows)

    # 7. Headline summary with attempt-level bootstrap CIs.
    summary = {"rounds": {r: SHORT[r] for r in ROUNDS}, "queries": int(len(clusters)),
               "attempts": int(len(set(clusters))), "nested_selection": summary_nested}
    for regime in REGIMES:
        e_v4 = pooled(ref_err[regime])
        e_v3 = pooled(run(regime, {"lam": 0.0}))
        e_reg = pooled(run(regime, {"w": 0.0}))
        summary[regime] = {
            "v4": stats(e_v4), "v4_mean_ci": cluster_ci(e_v4, clusters).tolist(),
            "v3": stats(e_v3), "regression": stats(e_reg),
            "v4_minus_regression_m": float((e_v4 - e_reg).mean()),
            "v4_minus_regression_ci": cluster_ci(e_v4 - e_reg, clusters).tolist(),
            "v4_minus_v3_m": float((e_v4 - e_v3).mean()),
            "v4_minus_v3_ci": cluster_ci(e_v4 - e_v3, clusters).tolist(),
            "lam_0.01_minus_v3_m": float((pooled(run(regime, {"lam": 0.01})) - e_v3).mean()),
            "lam_0.01_minus_v3_ci": cluster_ci(pooled(run(regime, {"lam": 0.01})) - e_v3, clusters).tolist(),
            "untouched_rounds_11-10_11-12": {"v4_mean_m": float(e_v4[untouched].mean()),
                                             "v3_mean_m": float(e_v3[untouched].mean()),
                                             "regression_mean_m": float(e_reg[untouched].mean())},
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k in REGIMES}, indent=1), flush=True)
    print(f"analysis done ({time.time() - t0:.0f} s)", flush=True)


def check(bank):
    """Harness checks on the original session split: (a) the fold trainer reproduces runs/baseline-repro's
    epoch-by-epoch validation curve; (b) the lookup code reproduces v3's 17.60 m and v4's 16.24 m."""
    from experiments.main_plus_v4.heading_lookup import train_heading
    from experiments.main_plus_v4.retrieval_fusion import regression_predictions
    from experiments.main_plus_v4.retrieval_iter2 import regression_hidden

    n_train = len(load("data/.retrieval-features", "train")["names"])
    train_idx, query_idx = np.arange(n_train), np.arange(n_train, len(bank["names"]))
    hidden, _ = regression_hidden("runs/baseline-repro/checkpoint.pt", bank["views"][0].float())
    reg = regression_predictions("runs/baseline-repro/validation_predictions.csv",
                                 [bank["names"][i] for i in query_idx])
    clean = bank["views"][0].float()
    predict, _ = train_heading(clean[train_idx], bank["heading"][train_idx].float(), "bins", 4, 60,
                               ~bank["is_video"][train_idx])
    look = Lookup(bank)
    fold = {"key": "check", "q": query_idx, "d": train_idx, "reg": reg, "thin2": None,
            "hidden_n": F.normalize(hidden.float(), dim=1), "head": {"dedicated": predict(clean[query_idx]).double()}}
    print(f"(b) v3 lookup on baseline-repro: {look.errors(fold, V3).mean():.3f} m (expected 17.600); "
          f"v4: {look.errors(fold, V4).mean():.3f} m (expected 16.240)", flush=True)
    if "--skip-train" in __import__("sys").argv:
        return
    log = Path("runs/baseline-repro.log").read_text(encoding="utf-8", errors="replace")
    expected = [float(m) for m in re.findall(r"val GPS mean ([\d.]+) m", log)]
    training, validation = manifest_samples()
    start = time.time()
    out = train_fold(samples=[*training, *validation], bank=bank, train_idx=train_idx, query_idx=query_idx)
    got = [float(f"{x:.1f}") for x in out["curve"]]
    print(f"(a) fold trainer curve: {got}\n    baseline-repro log: {expected} ({time.time() - start:.0f} s)",
          flush=True)
    print("(a) MATCH" if got == expected else "(a) MISMATCH", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify the harness against runs/baseline-repro")
    parser.add_argument("--skip-train", action="store_true", help="with --check, only check the lookup")
    parser.add_argument("--analyse-only", action="store_true", help="skip training; use cached fold outputs")
    args = parser.parse_args()
    bank = build_bank()
    attach_headings(bank)
    print(f"Bank: {len(bank['names'])} images, views {tuple(bank['views'].shape)}", flush=True)
    if args.check:
        check(bank)
        return
    folds = make_folds(bank)
    training, validation = manifest_samples()
    samples = [*training, *validation]
    if [s.name for s in samples] != bank["names"]:
        raise ValueError("Bank order differs from the manifest order.")
    fold_dir = OUT / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    outputs, headings = {}, {}
    for (r, regime), (train_idx, query_idx) in folds.items():
        path = fold_dir / f"{r}_{regime}.pt"
        if not path.is_file():
            if args.analyse_only:
                raise FileNotFoundError(path)
            start = time.time()
            print(f"Training fold {SHORT[r]} [{regime}]: {len(train_idx)} training images "
                  f"({int(bank['is_video'][train_idx].sum())} video), {len(query_idx)} queries", flush=True)
            out = train_fold(samples, bank, train_idx, query_idx)
            torch.save(out, path)
            print(f"  regression epoch-20 mean {out['curve'][-1]:.2f} m (best epoch {min(out['curve']):.2f} m), "
                  f"{time.time() - start:.0f} s", flush=True)
        outputs[r, regime] = torch.load(path, weights_only=False)
        head_path = fold_dir / f"{r}_{regime}_heading.pt"
        if not head_path.is_file():
            if args.analyse_only:
                raise FileNotFoundError(head_path)
            start = time.time()
            torch.save(heading_fold(bank, samples, outputs[r, regime]), head_path)
            print(f"Heading predictor {SHORT[r]} [{regime}]: {time.time() - start:.0f} s", flush=True)
        headings[r, regime] = torch.load(head_path, weights_only=False)
    analyse(bank, outputs, headings)


if __name__ == "__main__":
    main()
