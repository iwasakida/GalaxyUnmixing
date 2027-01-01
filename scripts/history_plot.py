"""Render the matched age gaps and held-out comparisons from Step 19 tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from history_fetch import OUT, ROOT


def run():
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.5))
    fig.subplots_adjust(left=0.29, right=0.955, top=0.91, bottom=0.115, hspace=0.84)
    g = pd.read_csv(OUT / "gaps.csv").query(
        "tol==0.05 and field=='age' and start=='before'"
    )
    d = pd.read_csv(OUT / "detection.csv").query("subset=='all'")
    for ax in axes:
        ax.axvline(0, ls=":", lw=1, color="#556778")
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_ylim(-0.55, 2.6)

    def point(ax, i, x, l, h, j, label):
        ax.errorbar(
            x,
            i + 0.14 - 0.28 * j,
            xerr=[[x - l], [h - x]],
            fmt=["o", "s"][j],
            color=["#006764", "#b74b1f"][j],
            capsize=3,
            ms=5,
            lw=1.6,
            label=label,
        )

    a, b = axes
    for i, (group, proxy) in enumerate(
        [("active", "fit"), ("wide", "fit"), ("wide", "alt")]
    ):
        for j, stage in enumerate(["before", "spatial"]):
            r = g.query("group==@group and proxy==@proxy and stage==@stage").iloc[0]
            point(
                a,
                2 - i,
                r.value,
                r.lo,
                r.hi,
                j,
                ["統制前", "両領域を統制"][j] if i == 0 else None,
            )
    a.set_yticks(
        [2, 1, 0],
        ["現在の活動も統制  4組", "構造を統制  122組", "別手法・構造を統制  90組"],
    )
    a.set_title("A    年齢の内外差のずれ", loc="left", pad=12)
    a.set_xlabel("中心 − 外側の対数年齢差を比較（TNG − MaNGA、dex）")
    a.set_xlim(-0.135, 0.13)
    for i, (mode, ref) in enumerate(
        [("spatial", "augmented"), ("spatial", "mean"), ("adjust", "residual")]
    ):
        for j, kind in enumerate(["LR", "XGB"]):
            r = d.query("mode==@mode and ref==@ref and model==@kind").iloc[0]
            point(
                b,
                2 - i,
                r.delta_value,
                r.delta_lo,
                r.delta_hi,
                j,
                ["LR", "XGBoost"][j] if not i else None,
            )
    b.set_yticks(
        [2, 1, 0], ["平均と内外差を追加", "平均に内外差を追加", "年齢・金属量を残差化"]
    )
    b.set_title("B    合体検出の改善幅（TNG 420銀河）", loc="left", pad=12)
    b.set_xlabel("ROC AUC の変化（正の値で改善）")
    b.set_xlim(-0.08, 0.26)
    for ax in axes:
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.03, 1.01),
            frameon=False,
            ncol=2,
            fontsize=8,
            columnspacing=0.8,
            handletextpad=0.3,
        )
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/history.{ext}", dpi=240)


if __name__ == "__main__":
    run()
