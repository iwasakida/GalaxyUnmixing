"""Render the external discrimination and observed reversal from checked CSVs."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from adapt_eval import MODES, OUT, ROOT


def run():
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    fig, (a, b) = plt.subplots(2, 1, figsize=(7, 5.7))
    fig.subplots_adjust(left=0.29, right=0.95, top=0.90, bottom=0.11, hspace=0.77)
    metrics = pd.read_csv(OUT / "metrics.csv").query(
        "sample=='main' and label=='major_post' and ref=='full'"
    )
    diff = (
        pd.read_csv(OUT / "differences.csv").query("key=='fitmean'").set_index("sample")
    )
    for ax, center in [(a, 0.5), (b, 0)]:
        ax.axvline(center, ls="--", lw=1, color="#545f67")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", alpha=0.17)
    for j, (kind, color, m) in enumerate(
        [("XGB", "#006764", "o"), ("LR", "#ab491e", "s")]
    ):
        for i, k in enumerate(MODES):
            r = metrics.query("model==@kind and mode==@k").iloc[0]
            a.errorbar(
                r.value,
                3 - i + 0.15 - 0.3 * j,
                xerr=[[r.value - r.lo], [r.hi - r.value]],
                color=color,
                fmt=m,
                capsize=3,
                lw=1.6,
                ms=5,
                label=kind if i == 0 else None,
            )
    a.set_title("A    合体後の識別（実銀河377件）", loc="left", pad=12)
    a.set_ylim(-0.55, 3.55)
    a.set_xlim(0.10, 0.70)
    a.set_yticks(
        [3, 2, 1, 0], ["全6変数", "金属量を除外", "CORAL", "金属量を除外 ＋ CORAL"]
    )
    a.set_xlabel("ROC AUC（破線は無作為な順位）")
    a.legend(
        loc="lower right",
        bbox_to_anchor=(1.03, 1.01),
        frameon=False,
        ncol=2,
        columnspacing=0.7,
        handletextpad=0.3,
        fontsize=8,
    )
    for i, k in enumerate(["sim", "observed", "matched"]):
        r = diff.loc[k] * 100
        b.errorbar(
            r.value,
            2 - i,
            xerr=[[r.value - r.lo], [r.hi - r.value]],
            color="#234a6b",
            fmt="D" if i == 0 else "o",
            capsize=3,
            lw=1.6,
            ms=5,
        )
    b.set_title("B    1〜3 Gyr前に生まれた星の質量割合", loc="left", pad=10)
    b.set_yticks(
        [2, 1, 0],
        [
            "TNG（71 / 349）",
            "MaNGA（279 / 98）",
            "質量・赤方偏移を統制\nMaNGA（97 / 97）",
        ],
    )
    b.set_ylim(-0.55, 2.55)
    b.set_xlim(-12, 12)
    b.set_xlabel("内外平均の群間差（合体群 − 対照群、パーセントポイント）")
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/adapt.{ext}", dpi=240)


if __name__ == "__main__":
    run()
