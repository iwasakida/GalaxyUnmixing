"""Render the fixed external comparison from the checked metrics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from external_labels import OUT, ROOT


def run():
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    q = pd.read_csv(OUT / "metrics.csv").query("scope=='all' and ref=='augmented'")
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 5.8))
    fig.subplots_adjust(left=0.305, right=0.95, top=0.89, bottom=0.11, hspace=0.78)
    for ax, center in [(a, 0.5), (b, 0)]:
        ax.axvline(center, ls="--", lw=1, color="#687780")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", alpha=0.18)
    for j, (kind, color, m) in enumerate(
        [("LR", "#006764", "o"), ("XGB", "#ab491e", "s")]
    ):
        d = q[q.model == kind]
        for ax, field, keys in [
            (a, "mode", ["augmented", "mean", "spatial"]),
            (b, "label", ["major_post", "any_post", "major_all", "tidal"]),
        ]:
            t = d[d.label == "major_post"] if ax == a else d[d["mode"] == "spatial"]
            for i, k in enumerate(keys):
                r = t[t[field] == k].iloc[0]
                v, l, h = (
                    (r.value, r.lo, r.hi)
                    if ax == a
                    else (r.delta_value, r.delta_lo, r.delta_hi)
                )
                ax.errorbar(
                    v,
                    len(keys) - 1 - i + 0.15 - 0.3 * j,
                    xerr=[[v - l], [h - v]],
                    color=color,
                    fmt=m,
                    capsize=3,
                    lw=1.6,
                    ms=5,
                    label=kind if i == 0 else None,
                )
        ax.set_ylim(-0.55, 3.55)
    a.set_ylim(-0.55, 2.55)
    a.set_xlim(0, 1)
    a.set_title("A    大規模合体後 26銀河と対照 9銀河", loc="left", pad=12)
    a.set_yticks(
        [2, 1, 0], ["現在の星形成まで", "過去の平均を追加", "さらに内外差を追加"]
    )
    a.set_xlabel("ROC AUC（破線は無作為な順位）")
    a.legend(
        loc="lower right",
        bbox_to_anchor=(1.05, 1.01),
        frameon=False,
        ncol=2,
        columnspacing=0.7,
        handletextpad=0.3,
        fontsize=8,
    )
    b.set_title("B    画像による判定別の改善幅", loc="left", pad=12)
    b.set_yticks(
        [3, 2, 1, 0],
        [
            "大規模合体後（26 / 9）",
            "大小の合体後（36 / 9）",
            "全段階の大規模合体（25 / 16）",
            "目視の潮汐構造（21 / 137）",
        ],
    )
    b.set_xlim(-0.31, 0.41)
    b.set_xlabel("過去の平均と内外差を加えた ROC AUC の変化")
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/external.{ext}", dpi=240)


if __name__ == "__main__":
    run()
