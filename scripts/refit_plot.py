"""Manuscript figures from the paired bootstrap outputs."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/refit"
FIG = ROOT / "paper/figures"
BLUE = "#145775"
RED = "#b74b22"
GREY = "#45535c"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
    }
)


def setup(ax, title, labels, unit, ref=0):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=11)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.axvline(ref, color="#7b8084", lw=0.9, ls="--")
    ax.grid(axis="x", color="0.91")
    ax.set_xlabel(unit)


def point(ax, i, row, style, p=""):
    val = row[p + "value"]
    ax.errorbar(
        val,
        i,
        xerr=[[val - row[p + "lo"]], [row[p + "hi"] - val]],
        fmt=["o", "s", "D"][style],
        ms=5,
        capsize=3,
        color=[BLUE, RED, GREY][style],
        lw=1.45,
    )


def finish(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=240)
    plt.close(fig)


def simulation(s):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(6.45, 2.3), gridspec_kw={"width_ratios": [0.88, 1.12]}
    )
    fig.subplots_adjust(left=0.15, right=0.975, top=0.81, bottom=0.24, wspace=0.94)
    setup(
        a,
        "A   History by image class",
        ["Post-merger", "Control"],
        "Recent major merger (%)",
    )
    a.set_xlim(-1, 28)
    for i, k in enumerate(["posmean_", "negmean_"]):
        point(a, i, s.loc["image", "tree_rate"], i, k)
    setup(
        b,
        "B   Stellar mass contrast",
        ["History", "Image", "Mix only", "Residual"],
        "Difference (percentage points)",
    )
    b.set_xlim(-2, 10)
    for i, k in enumerate(
        [
            ("tree", "ppxf"),
            ("image", "ppxf"),
            ("image", "mix_only"),
            ("image", "residual"),
        ]
    ):
        point(b, i, s.loc[k], min(i, 2))
    finish(fig, "mixture")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 2.6))
    fig.subplots_adjust(left=0.16, right=0.955, top=0.82, bottom=0.22, wspace=0.88)
    setup(
        a,
        "A   Same 565 projections",
        ["History, 2 Gyr", "History, 1 Gyr", "Image"],
        "ROC area",
        0.5,
    )
    a.set_xlim(0.43, 0.97)
    for i, l in enumerate(["tree", "short", "image"]):
        for j, k in enumerate(["ppxf", "score"]):
            point(a, i + 0.13 * (2 * j - 1), s.loc[l, k], j, "auc_")
    setup(b, "B   Radial information", ["History", "Image"], "Change in ROC area")
    q = pd.read_csv(OUT / "splits.csv")
    for i, k in enumerate(["tree", "image"]):
        t = q.query("target==@k and split=='template'")
        v = np.sort(t.both_auc - t.mean_auc)
        b.scatter(v, i + np.linspace(-0.21, 0.21, len(v)), s=12, color=GREY, alpha=0.8)
    b.set_xlim(-0.02, 0.075)
    b.set_xticks([0, 0.03, 0.06])
    finish(fig, "ranking")


def observation(q):
    s = q.loc["paired", "major_post"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.45, 2.5))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.82, bottom=0.24, wspace=0.84)
    setup(
        a,
        "A   MaNGA by aperture",
        ["0–2 kpc", "2–4 kpc", "Mean"],
        "Difference (percentage points)",
    )
    for i, cols in enumerate([["in", "p0"], ["out", "p1"], ["fixed", "ppxf"]]):
        for j, k in enumerate(cols):
            point(a, i + 0.13 * (2 * j - 1), s.loc[k], j)
    setup(
        b,
        "B   pPXF by sample",
        ["Catalogue", "Surrogate", "Matched"],
        "Difference (percentage points)",
    )
    for i, k in enumerate(
        [("paired", "major_post"), ("paired", "median"), ("matched", "major_post")]
    ):
        point(b, i, q.loc[(*k, "ppxf")], 1)
    lo = min(a.get_xlim()[0], b.get_xlim()[0])
    hi = max(a.get_xlim()[1], b.get_xlim()[1])
    a.set_xlim(lo, hi)
    b.set_xlim(lo, hi)
    finish(fig, "refit")


def overlap():
    t = (
        pd.read_csv(OUT / "overlap.csv")
        .query("sample=='mean'")
        .set_index(["stage", "field"])
        .sort_index()
    )
    fig, a = plt.subplots(figsize=(6.45, 2.54))
    fig.subplots_adjust(left=0.245, right=0.965, top=0.945, bottom=0.22)
    setup(
        a,
        "",
        ["Unweighted", "Base", "Base + shape", "Base + activity", "All variables"],
        "Post-merger minus control (percentage points)",
    )
    for i, stage in enumerate(["raw", "base", "morph", "activity", "joint"]):
        for j, key in enumerate(["fixed", "ppxf"]):
            point(a, i + 0.14 * (2 * j - 1), t.loc[stage, key], j)
    finish(fig, "overlap")


def run():
    overlap()
    FIG.mkdir(exist_ok=True)
    q = (
        pd.read_csv(OUT / "summary.csv")
        .set_index(["group", "label", "field"])
        .sort_index()
    )
    simulation(q.loc["selected"])
    observation(q)


if __name__ == "__main__":
    run()
