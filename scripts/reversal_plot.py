"""Step 22: plot the two group means and paired changes from checked tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reversal_data import OUT, ROOT


def run():
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(7.2, 6.7), gridspec_kw={"height_ratios": [4, 5]}
    )
    fig.subplots_adjust(left=0.31, right=0.95, top=0.92, bottom=0.10, hspace=0.66)
    gaps = pd.read_csv(OUT / "gaps.csv").set_index(["sample", "key"])
    ov = (
        pd.read_csv(OUT / "overlap.csv")
        .query("sample=='major_post'")
        .set_index(["stage", "field"])
    )
    for ax in [a, b]:
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.grid(axis="x", alpha=0.16)
    blue = "#006764"
    red = "#b74b1f"
    for i, tag in enumerate(
        ["sim", "label_major_post", "label_major_all", "label_any_all"]
    ):
        r = gaps.loc[(tag, "fitmean")]
        a.plot([r.positive, r.negative], [3 - i, 3 - i], color="#70868e", lw=1.4)
        a.plot(r.positive, 3 - i, "o", color=blue, label="合体群" if i == 0 else None)
        a.plot(r.negative, 3 - i, "s", color=red, label="対照群" if i == 0 else None)
    a.set_xlim(0, 24)
    a.set_ylim(-0.5, 3.5)
    a.set_yticks(
        [3, 2, 1, 0],
        [
            "TNG・過去2 Gyr（71 / 349）",
            "大規模合体後（279 / 98）",
            "大規模・全段階（347 / 439）",
            "大小・全段階（636 / 439）",
        ],
    )
    a.set_title("A    合体判定と対照群の違い", loc="left", pad=12)
    a.set_xlabel("1〜3 Gyr前に生まれた星の質量割合（%）")
    b.axvline(0, ls="--", lw=1, color="#53606b")
    for j, (key, name, color, marker) in enumerate(
        [("fitmean", "MILES", blue, "o"), ("mastar_equal", "MaStar", red, "s")]
    ):
        for i, stage in enumerate(["raw", "base", "morph", "activity", "joint"]):
            r = ov.loc[(stage, key)]
            b.errorbar(
                r.value,
                4 - i + 0.15 - 0.3 * j,
                xerr=[[r.value - r.lo], [r.hi - r.value]],
                color=color,
                fmt=marker,
                ms=5,
                capsize=3,
                label=name if not i else None,
            )
    b.set_ylim(-0.55, 4.55)
    b.set_xlim(-11, 9)
    b.set_xticks([-10, -5, 0, 5])
    b.set_yticks(
        [4, 3, 2, 1, 0],
        [
            "統制前",
            "基本4変数",
            "基本 ＋ 光の集中度",
            "基本 ＋ 内外のHα",
            "基本 ＋ 集中度とHα",
        ],
    )
    b.set_title("B    MaNGAの標本構成を統制", loc="left", pad=12)
    b.set_xlabel("合体後群 − 対照群（パーセントポイント）")
    for ax in [a, b]:
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1.04, 1.01),
            frameon=False,
            ncol=2,
            handletextpad=0.2,
            columnspacing=0.55,
            fontsize=8,
        )
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/reversal.{ext}", dpi=240)


if __name__ == "__main__":
    run()
