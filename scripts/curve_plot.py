"""Display holdout means, subsampling variation and the earlier cohort."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from curve_data import OUT, read


def plot():
    rows = read(OUT / "curve.csv")
    old = read(OUT / "runs.csv")[:3]
    plt.rcParams["font.family"] = "Hiragino Sans"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    palette = [
        ("control", "質量・サイズ", "#526881"),
        ("radial", "＋半径分布", "#bf6326"),
        ("spatial", "＋半径・方位分布", "#007b72"),
    ]
    for ax, key, title in zip(
        axes,
        ("brier", "auc"),
        ("Brier スコア（低いほど良い）", "AUROC（高いほど良い）"),
    ):
        for model, label, color in palette:
            s = [r for r in rows if r["model"] == model]
            x = [int(r["n"]) for r in s]
            values, lo, hi = [
                [float(r[key + suffix]) for r in s] for suffix in ("", "_p10", "_p90")
            ]
            ax.plot(x, values, "o-", ms=4, color=color, label=label, lw=2)
            ax.fill_between(x[:-1], lo[:-1], hi[:-1], alpha=0.10, color=color, lw=0)
        ax.scatter(
            [25],
            [float(old[2][key])],
            facecolors="white",
            edgecolors="#007b72",
            s=90,
            marker="D",
            zorder=6,
            label="旧25銀河・空間モデル",
        )
        ax.set_xticks(x)
        ax.tick_params(labelsize=9, length=0, pad=6)
        ax.set_xlabel("学習銀河数", labelpad=8)
        ax.set_title(title, pad=12)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False
    )
    fig.text(
        0.5,
        0.035,
        "評価は同じ55銀河。帯は学習標本を100回抽出したときの10〜90パーセンタイル。全件は1回。",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.90), w_pad=3)
    fig.savefig(OUT / "learning_curve.png", dpi=180)


if __name__ == "__main__":
    plot()
