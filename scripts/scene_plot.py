"""Render the verified Step 24 contrasts at manuscript width."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run():
    t = pd.read_csv(ROOT / "results/scene/summary.csv").set_index(
        ["scope", "case", "sfh"]
    )
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 9,
            "pdf.fonttype": 3,
            "axes.unicode_minus": False,
        }
    )
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.1, 5.2))
    fig.subplots_adjust(left=0.32, right=0.95, top=0.91, bottom=0.12, hspace=0.72)
    for ax, title, labels in [
        (
            a,
            "a    TNG  画像判定の変化",
            ["母銀河のみ", "近傍光", "減光", "近傍光＋減光"],
        ),
        (
            b,
            "b    固定半径での分光推定",
            ["TNG  両効果・粒子", "TNG  両効果・pPXF", "MaNGA  FIREFLY", "MaNGA  pPXF"],
        ),
    ]:
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_yticks(range(4), labels)
        ax.set_ylim(3.6, -0.6)
        ax.axvline(0, color="#565e64", lw=1, ls="--")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.15)

    def point(ax, y, key, color, marker):
        r = t.loc[key]
        ax.errorbar(
            r.value,
            y,
            xerr=[[r.value - r.lo], [r.hi - r.value]],
            fmt=marker,
            ms=5,
            capsize=2,
            color=color,
        )

    for i, c in enumerate(["base", "near", "dust", "both"]):
        point(a, i, ("all", c, "relative"), "#006c74", "o")
    for i, (scope, c, k) in enumerate(
        [
            ("all", "both", "particle"),
            ("all", "both", "screen"),
            ("real", "image", "firefly"),
            ("real", "image", "ppxf"),
        ]
    ):
        point(
            b,
            i,
            (scope, c, k),
            "#006c74" if i < 2 else "#ad4918",
            "o" if i < 2 else "s",
        )
    b.set_xlabel("1–3 Gyr の星質量割合の群間差（ポイント、95% 区間）")
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"figures/scene.{ext}", dpi=240)


if __name__ == "__main__":
    run()
