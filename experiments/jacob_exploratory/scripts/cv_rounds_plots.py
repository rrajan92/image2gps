"""Figures for the leave-one-round-out cross-validation of v4 (reads runs/cv-rounds/*.csv, writes
figures/cv_*.png).

Palette: the dataviz skill's validated default, first three categorical slots (pass all-pairs CVD checks).
Orange and aqua sit below 3:1 contrast on white, so lines and bars also carry direct labels or values.
"""

import csv
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

RUNS = Path("runs/cv-rounds")
FIG = Path("figures")
DATA = Path("data/processed-session-holdout")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
REGIMES = ("K", "N", "F")
REGIME = {"K": "Known spots", "N": "New point (other route's photos ~10 m away)",
          "F": "Video only nearby (no photo within 25 m)"}
SHORT_REGIME = {"K": "Known spots", "N": "New point", "F": "Video only nearby"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "axes.edgecolor": GRID, "axes.linewidth": 1, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.titlelocation": "left", "axes.titlecolor": TEXT, "font.weight": "normal",
    "axes.axisbelow": True, "figure.dpi": 200, "savefig.bbox": "tight", "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def read(name):
    with (RUNS / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(value):
    return float(value) if value not in ("", "nan") else math.nan


def sensitivity():
    rows = read("sweeps.csv")
    params = [("w", "Blend weight w (lookup share)", False, 0.8),
              ("delta", "Video handicap δ", False, 0.03),
              ("beta", "Shared-projection weight β", False, 0.5),
              ("lam", "Heading bonus λ", False, 0.03),
              ("k", "Neighbours k", True, 10),
              ("T", "Temperature T", True, 0.005)]
    fig, axes = plt.subplots(3, 6, figsize=(16, 8), sharey="row")
    for col, (param, label, log, v4) in enumerate(params):
        for row, regime in enumerate(REGIMES):
            ax = axes[row, col]
            pts = sorted((float(r["value"]), num(r["mean_m"])) for r in rows
                         if r["param"] == param and r["regime"] == regime
                         and r["value"] not in ("uniform", "inf (photos only)"))
            x, y = np.array(pts).T
            ax.plot(x, y, color=BLUE, lw=2)
            ax.scatter(x, y, s=18, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
            yv = dict(pts)[v4]
            ax.scatter([v4], [yv], s=64, color=BLUE, edgecolor="white", linewidth=2, zorder=4)
            ax.annotate(f"v4  {yv:.1f}", (v4, yv), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
            extra = [r for r in rows if r["param"] == param and r["regime"] == regime
                     and r["value"] in ("uniform", "inf (photos only)")]
            if extra:
                name = "plain average" if extra[0]["value"] == "uniform" else "photos-only album"
                value = num(extra[0]["mean_m"])
                ax.text(0.98, 0.95, f"{name}: " + ("n/a" if math.isnan(value) else f"{value:.1f} m"),
                        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TEXT2)
            if log:
                ticks = [1, 2, 5, 10, 20, 50] if param == "k" else [0.001, 0.003, 0.01, 0.03]
                ax.set_xscale("log")
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{v:g}" for v in ticks])
                ax.minorticks_off()
            if row == 2:
                ax.set_xlabel(label)
            if col == 0:
                ax.set_ylabel(f"{SHORT_REGIME[regime]}\nmean error (m)")
    fig.suptitle("Sensitivity of v4 to each setting, one at a time (5-fold leave-one-round-out, 1,636 photos)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "cv_sensitivity.png")
    plt.close(fig)


def cdf():
    rows = read("per_image.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    series = [("regression_error_m", "Regression only", ORANGE), ("v3_error_m", "v3", AQUA),
              ("v4_error_m", "v4", BLUE)]
    for ax, regime in zip(axes, REGIMES):
        sub = [r for r in rows if r["regime"] == regime]
        medians = []
        for key, label, color in series:
            e = np.sort([float(r[key]) for r in sub])
            ax.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=color, lw=2, label=label)
            medians.append((np.median(e), label, color))
        for x, _, color in medians:
            ax.scatter([x], [50], s=40, color=color, edgecolor="white", linewidth=2, zorder=4)
        ax.set_xscale("log")
        ticks = [1, 2, 5, 10, 25, 50, 100, 250]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(1, 500)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Error (m, log scale); dots mark each median")
        ax.set_title(REGIME[regime] + "\nmedian: " + " · ".join(f"{lab} {x:.1f} m" for x, lab, _ in medians),
                     fontsize=9)
    axes[0].set_ylabel("Photos within this error (%)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Error distribution, pooled over the 5 held-out rounds (1,636 photos)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "cv_error_cdf.png")
    plt.close(fig)


def hbar(ax, y, value, color, xspan, height=0.56):
    """Horizontal bar from 0 with a rounded data end and a square baseline end."""
    if not value or math.isnan(value):
        return
    radius = min(0.012 * xspan, abs(value) / 2)
    ax.add_patch(FancyBboxPatch((min(0, value), y - height / 2), abs(value), height,
                                boxstyle=f"round,pad=0,rounding_size={radius}",
                                mutation_aspect=height / (0.06 * xspan), facecolor=color, edgecolor="none", zorder=2))
    half = value / 2
    ax.add_patch(Rectangle((min(0, half), y - height / 2), abs(half), height, facecolor=color, edgecolor="none",
                           zorder=2, antialiased=False))


def ablation():
    rows = read("ablation.csv")
    order = [r["variant"] for r in rows if r["regime"] == "K" and r["variant"] != "v4 (full)"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), sharey=True)
    for ax, regime in zip(axes, REGIMES):
        sub = {r["variant"]: r for r in rows if r["regime"] == regime}
        ref = float(sub["v4 (full)"]["mean_m"])
        vals = [(num(sub[n]["delta_vs_v4_m"]), num(sub[n]["delta_ci_lo"]), num(sub[n]["delta_ci_hi"])) for n in order]
        finite = [v for trio in vals for v in trio if not math.isnan(v)]
        lo_lim, hi_lim = min(-2, min(finite) - 1), max(finite) * 1.22 + 3
        for i, (d, lo, hi) in enumerate(vals):
            if math.isnan(d):
                ax.text(0.5, i, "n/a: no photos left in the album", va="center", fontsize=8, color=TEXT2)
                continue
            hbar(ax, i, d, BLUE, hi_lim - lo_lim)
            ax.plot([lo, hi], [i, i], color=TEXT2, lw=1, zorder=3)
            ax.text(max(hi, d, 0) + 0.015 * (hi_lim - lo_lim), i, f"{d:+.1f}", va="center", fontsize=8, color=TEXT)
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_xlim(lo_lim, hi_lim)
        ax.set_ylim(len(order) - 0.4, -0.6)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{REGIME[regime]}\nv4 = {ref:.1f} m mean")
        ax.set_xlabel("Change in mean error vs v4 (m)\nline = 95% CI over photo attempts")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    fig.suptitle("Ablation: change one piece of v4 at a time (positive = worse)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "cv_ablation.png")
    plt.close(fig)


def per_fold():
    rows = read("per_fold.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    series = (("regression_mean_m", ORANGE, "Regression only"), ("v3_mean_m", AQUA, "v3"), ("v4_mean_m", BLUE, "v4"))
    width = 0.26
    for ax, regime in zip(axes, REGIMES):
        sub = [r for r in rows if r["regime"] == regime]
        labels = [r["held_out_round"] + ("*" if r["used_for_tuning"] == "True" else "") for r in sub]
        x = np.arange(len(sub))
        for j, (key, color, name) in enumerate(series):
            vals = [float(r[key]) for r in sub]
            xs = x + (j - 1) * (width + 0.02)
            ax.bar(xs, vals, width, color=color, label=name)
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 0.6, f"{v:.0f}", ha="center", fontsize=7, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(["\n".join(textwrap.wrap(lab, 11)) for lab in labels], fontsize=8)
        ax.set_ylim(0, max(float(r[key]) for r in sub for key, _, _ in series) * 1.12)
        ax.grid(axis="x", visible=False)
        ax.set_title(REGIME[regime])
        ax.set_ylabel("Mean error (m)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", fontsize=9, ncol=3)
    fig.suptitle("Mean error for each held-out round  (* = round used to choose some of v4's settings)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "cv_per_fold.png")
    plt.close(fig)


def qualitative():
    rows = [r for r in read("per_image.csv") if r["regime"] == "K"]
    errors = np.array([float(r["v4_error_m"]) for r in rows])
    success = rows[int(np.argmin(np.abs(errors - np.percentile(errors, 25))))]
    worst = sorted(rows, key=lambda r: -float(r["v4_error_m"]))
    failure = next(r for r in worst if float(r["top1_distance_m"]) > 50)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4))
    for row, (case, r) in enumerate((("Success", success), ("Failure", failure))):
        for col, key in enumerate(("image", "top1_image")):
            ax = axes[row, col]
            with Image.open(DATA / r[key]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((900, 900))
                ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if col == 0:
                text = (f"{case}: test photo, {r['round']}\nv4 error {float(r['v4_error_m']):.1f} m "
                        f"(regression {float(r['regression_error_m']):.1f} m)")
            else:
                kind = "video frame" if r["top1_is_video"] == "True" else "photo"
                text = f"Top lookup match ({kind})\ntaken {float(r['top1_distance_m']):.1f} m from the test photo"
            ax.set_title(text, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "cv_qualitative.png")
    plt.close(fig)
    return success["image"], failure["image"]


def main():
    FIG.mkdir(exist_ok=True)
    sensitivity()
    cdf()
    ablation()
    per_fold()
    print("qualitative examples:", qualitative())


if __name__ == "__main__":
    main()
