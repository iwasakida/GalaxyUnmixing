"""Display all independent pairs, so sample size and errors remain visible."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from count_data import OUT
from matplotlib import font_manager
from matplotlib import pyplot as plt

font = next(Path("/System/Library/Fonts").glob("*角* W4.ttc"))
font_manager.fontManager.addfont(font)
plt.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "font.size": 11,
        "axes.unicode_minus": False,
    }
)
labels = {
    "size_mass": "恒星質量・半質量半径",
    "mass_diagnostic": "質量マッチングの診断",
    "radial": "半径プロファイル",
    "density": "CNN　面密度",
    "population": "CNN　＋年齢・金属量",
    "full": "CNN　＋速度・速度分散",
    "shuffled": "CNN　方位角をシャッフル",
    "permuted": "CNN　学習ラベルを置換",
}
folder = OUT / "final"
with (folder / "metrics.csv").open() as f:
    metrics = {
        r["method"]: r
        for r in csv.DictReader(f)
        if r["split"] == "test" and r["view"] == "mean" and r["seed"] == "ensemble"
    }
with (folder / "predictions.csv").open() as f:
    preds = [r for r in csv.DictReader(f) if r["split"] == "test"]
n = int(metrics["full"]["pairs"])
fig = plt.figure(figsize=(13.8, 7.6))
fig.text(
    0.04,
    0.92,
    "主要な供給元が 1 個か 2 個か、どこまで識別できたか",
    fontsize=21,
    color="#112940",
)
fig.text(
    0.04,
    0.86,
    f"TNG100-1　独立テスト {n} ペア（{2 * n} 銀河）　｜　3 視線・3 シードの平均予測　｜　探索的評価",
    fontsize=12,
    color="#445969",
)
ax = fig.add_axes([0.235, 0.185, 0.29, 0.60])
right = fig.add_axes([0.695, 0.185, 0.265, 0.60])
y = np.arange(len(labels))
for axis in (ax, right):
    axis.set_ylim(len(y) - 0.5, -0.5)
    axis.set_yticks(y)
    axis.set_xlim(-0.02, 1.02)
    axis.axhspan(4.52, 5.48, color="#e2f4f1")
    axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axis.grid(axis="x", color="#dde4e9", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.axvline(0.5, ls="--", color="#8293a5", lw=1)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=7)
ax.set_yticklabels(list(labels.values()))
right.set_yticklabels([])
ax.set_title("AUROC   ↑", fontsize=12, pad=12)
right.set_title("各銀河を「2 個」と予測した確率", fontsize=12, pad=12)
fig.text(0.61, 0.806, "Brier  ↓", ha="center", fontsize=12)
for i, key in enumerate(labels):
    row = metrics[key]
    auc = float(row["auroc"])
    ax.plot([0, auc], [i, i], lw=2, color="#95a5b1")
    ax.scatter(auc, i, s=58, color="#0b8277" if key == "full" else "#234c6b", zorder=5)
    ax.annotate(
        f"{auc:.2f}", (auc, i), xytext=(9, 0), textcoords="offset points", va="center"
    )
    ax.text(1.325, i, f"{float(row['brier']):.3f}", va="center", ha="center")
    for k in range(n):
        val = [
            np.mean(
                [
                    float(r["mean"])
                    for r in preds
                    if r["method"] == key
                    and int(r["pair"]) == k
                    and int(r["target"]) == t
                ]
            )
            for t in (0, 1)
        ]
        dy = (k - (n - 1) / 2) * 0.65 / n
        right.plot(val, [i + dy] * 2, color="#8393a0", zorder=2, lw=1)
        for j, color in enumerate(["#127aaf", "#e56b23"]):
            right.scatter(
                val[j],
                i + dy,
                s=31,
                color=color,
                marker="o" if j else "s",
                zorder=3,
                edgecolor="white",
                linewidth=0.4,
            )
fig.text(
    0.043,
    0.082,
    "破線は 0.5。質量マッチングの診断には球内の総質量と合体由来質量を使用。",
    color="#455b70",
)
fig.text(
    0.043,
    0.039,
    "右図の線は同じペア。オレンジの点が青の点より右なら、ペア内での順位が正しい。",
    color="#455b70",
)
fig.text(0.70, 0.075, "■  供給元 1 個", color="#127aaf")
fig.text(0.84, 0.075, "●  供給元 2 個", color="#d45917")
fig.savefig(folder / "count.png", dpi=150)
