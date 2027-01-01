"""Regenerate the contrasts and representative mock observations."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from labelswap_calibrate import OUT, ROOT


def run():
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    q = pd.read_csv(OUT / "comparison.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 6.0))
    fig.subplots_adjust(left=0.30, right=0.94, top=0.91, bottom=0.11, hspace=0.75)
    for ax in [a, b]:
        ax.axvline(0, color="#616978", ls="--", lw=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.18)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.set_xlim(-12, 12)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xlabel("合体後群 − 対照群（パーセントポイント）")
    for j, (k, label, color, m) in enumerate(
        [("fixed", "固定", "#086665", "o"), ("median", "中央値近似", "#b4491a", "s")]
    ):
        main = q.query("mode==@k and period==2").set_index("case")
        obs = q.query("mode==@k and case=='observed'").iloc[0]
        for ax, arr in [
            (a, [(main.loc["main"], "tree_"), (main.loc["main"], ""), (obs, "")]),
            (b, [(main.loc[n], "") for n in ["deep", "blur", "stat", "vote"]]),
        ]:
            for i, (r, pre) in enumerate(arr):
                v = r[pre + "value"]
                ax.errorbar(
                    v,
                    len(arr) - 1 - i + 0.15 - 0.3 * j,
                    xerr=[[v - r[pre + "lo"]], [r[pre + "hi"] - v]],
                    fmt=m,
                    color=color,
                    ms=5,
                    capsize=3,
                    lw=1.6,
                    label=label if i == 0 else None,
                )
    a.set_title("A    同じTNG標本の判定を交換", loc="left", pad=12)
    a.legend(
        loc="lower right",
        bbox_to_anchor=(1.05, 1.01),
        frameon=False,
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.3,
        fontsize=8,
    )
    a.set_yticks(
        [2, 1, 0], ["TNG・真の合体履歴", "TNG・模擬画像の判定", "MaNGA・画像の判定"]
    )
    a.set_ylim(-0.55, 2.55)
    b.set_title("B    TNGの画像条件と集計法を変更", loc="left", pad=10)
    b.set_yticks(
        [3, 2, 1, 0],
        ["背景雑音を低減", "空間分解能を低下", "別のSérsic推定", "3方向の多数決"],
    )
    b.set_ylim(-0.6, 3.6)
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"figures/labelswap.{ext}", dpi=240)


if __name__ == "__main__":
    run()
