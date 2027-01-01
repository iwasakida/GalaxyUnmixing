"""Same-scale performance panels for the two scalar settings."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ab_data import OUT, SETS
from matplotlib.colors import LinearSegmentedColormap


def plot():
    with (OUT / "metrics.csv").open() as f:
        rows = {(r["model"], int(r["D"]), r["input"]): r for r in csv.DictReader(f)}
    plt.rcParams["font.family"] = "Hiragino Sans"
    models = ["LR", "RF", "XGB", "CNN"]
    labels = [
        "スカラーのみ",
        "画素マスク",
        "恒星密度",
        "年齢",
        "金属量",
        "視線速度",
        "速度分散",
        "密度＋年齢",
        "＋金属量",
        "＋視線速度",
        "＋速度分散（全量）",
    ]
    cmap = LinearSegmentedColormap.from_list(
        "performance", ["#fee1c8", "#f7f6f2", "#a2dcd8", "#006260"]
    )
    for metric, title in [("auc", "AUROC   ↑"), ("brier", "Brier   ↓")]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 6))
        vals = np.array(
            [
                [[float(rows[m, d, k][metric]) for m in models] for k in SETS]
                for d in range(2)
            ]
        )
        score = vals if metric == "auc" else -vals
        norm = plt.Normalize(score.min(), score.max())
        for d, ax in enumerate(axes):
            ax.imshow(score[d], aspect="auto", cmap=cmap, norm=norm)
            for i, j in np.ndindex(vals[d].shape):
                ax.text(
                    j,
                    i,
                    f"{vals[d, i, j]:.3f}",
                    ha="center",
                    va="center",
                    color="white" if norm(score[d, i, j]) > 0.81 else "#132e39",
                    fontsize=11,
                )
            ax.set_xticks(range(4), models)
            ax.set_yticks(range(len(labels)), labels if d == 0 else [])
            ax.set_title(("合体由来質量なし", "合体由来質量あり")[d], pad=12)
            ax.xaxis.tick_top()
            ax.tick_params(length=0, pad=7)
            for y in [1.5, 6.5]:
                ax.axhline(y, color="white", lw=3)
            ax.spines[:].set_visible(False)
        fig.suptitle(title + "    ｜    学習 165銀河   ・   評価 55銀河", fontsize=15)
        fig.text(
            0.5,
            0.015,
            "中央の5行は単独追加、下4行は累積追加。濃い緑ほど高性能。",
            ha="center",
        )
        fig.tight_layout(rect=(0, 0.045, 1, 0.98))
        fig.savefig(OUT / f"{metric}.png", dpi=180)


if __name__ == "__main__":
    plot()
