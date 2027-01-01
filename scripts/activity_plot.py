"""Step 18: common-target age gap, held-out predictions and observational support."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from activity_fetch import OUT, ROOT


def point(ax, i, r, color, marker):
    ax.errorbar(
        r.value,
        i,
        xerr=[[r.value - r.lo], [r.hi - r.value]],
        fmt=marker,
        color=color,
        ms=6,
        lw=1.5,
        capsize=4,
    )


def plot():
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    ink = "#153651"
    teal = "#007367"
    red = "#ad461f"
    d = (
        pd.read_csv(OUT / "matched.csv")
        .query("case=='main' and field=='age'")
        .set_index("stage")
    )
    a = (
        pd.read_csv(OUT / "detection.csv")
        .query("subset=='matched' and model=='XGB'")
        .set_index("mode")
    )
    c = pd.read_csv(OUT / "catalog.csv").query("matched")
    assert len(c) == int(d.loc["both", "n"]) == int(a.loc["base", "n"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.9))
    fig.subplots_adjust(left=0.126, right=0.973, bottom=0.32, top=0.72, wspace=0.69)
    fig.text(
        0.038,
        0.91,
        "星形成の強さと分布を揃えても、年齢の内外差にずれが残る",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.038,
        0.825,
        f"同じ MaNGA {len(c)} 天体と TNG100 の比較   /   中心は 2 kpc 未満、外側は 2〜4 kpc   /   検出対象は過去 2 Gyr の質量比 1/4 以上の合体",
        color=ink,
        fontsize=11,
    )
    x, y, z = axes
    for ax in axes:
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e9ee")
        ax.tick_params(length=0, pad=6)
    x.set_title("(a)  質量加重年齢の内外差", loc="left", pad=14)
    for i, key in enumerate(["prior", "structure", "level", "both"]):
        point(x, 3 - i, d.loc[key], teal if i == 3 else ink, "D" if i == 3 else "o")
    x.axvline(0, color=ink, ls="--", lw=0.8)
    x.set(
        yticks=range(4),
        yticklabels=["＋ 外側の割合", "＋ 星形成の強さ", "質量・集中度", "前回の対応"],
        ylim=(-0.5, 3.5),
        xlabel="内外差の差  TNG − MaNGA（dex）",
    )
    y.set_title("(b)  模擬銀河での合体検出", loc="left", pad=14)
    y.axvline(0.5, color=ink, ls="--", lw=0.8)
    for i, key in enumerate(["base", "augmented", "residual"]):
        point(y, 2 - i, a.loc[key], ink if i == 0 else teal, "o" if i == 0 else "D")
    y.set(
        yticks=range(3),
        yticklabels=["星形成等を回帰調整", "星形成を追加", "密度・年齢・金属量"],
        ylim=(-0.5, 2.5),
        xlabel="XGBoost の分割外 AUC",
        xlim=(0.2, 0.8),
        xticks=np.arange(0.2, 0.81, 0.1),
    )
    z.set_title("(c)  実銀河の適用範囲と順位", loc="left", pad=14)
    z.axvline(1, color=ink, lw=0.9, ls="--")
    z.axhline(80, color=ink, lw=0.9, ls="--")
    z.set_xscale("log")
    z.set_xticks([0.5, 1, 2, 4, 8], labels=["0.5", "1", "2", "4", "8"])
    z.minorticks_off()
    z.fill_between([0.3, 1], 80, 100, color=teal, alpha=0.12)
    z.text(
        0.55, 90, f"{int(c.priority.sum())} 件", ha="center", va="center", color=teal
    )
    for ok, mark, col in [(True, "o", teal), (False, "^", red)]:
        sub = c[c.within == ok]
        z.scatter(
            sub[["augmented_distance", "residual_distance"]].max(axis=1),
            sub.min_rank,
            marker=mark,
            color=col,
            s=24,
        )
    z.set(
        xlim=(0.3, c[["augmented_distance", "residual_distance"]].max().max() * 1.08),
        ylim=(0, 103),
        xlabel="学習範囲の上限に対する距離の比（対数軸）",
        ylabel="4 通りの予測順位の最低値（百分位）",
    )
    fig.text(
        0.038,
        0.17,
        "(a) 中心 − 外側の平均を比較。前回は Step 17 の対応、その下は順に条件を追加して再対応。(b) 34 銀河中 7 件が合体あり。破線は偶然水準。",
        fontsize=9,
        color=ink,
    )
    fig.text(
        0.038,
        0.113,
        "横線は (a) 対応ペア、(b) 銀河を単位とする各点の 95% 区間。TNG の 3 方向は同じ銀河として再抽出した。",
        fontsize=9,
        color=ink,
    )
    fig.text(
        0.038,
        0.056,
        "(c) 丸は両方の推定法で学習範囲内、三角は範囲外。左上の領域は距離比 1 以下かつ全予測で上位 20%。順位は合体確率を示さない。",
        fontsize=9,
        color=ink,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"figures/activity.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
