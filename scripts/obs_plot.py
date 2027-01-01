"""Plot matched MaNGA mock estimates for the central region."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from memory_bits import FIELDS
from obs_measure import OUT, TIMES, read


def draw():
    plt.rcParams.update(
        {"font.family": "Hiragino Sans", "axes.unicode_minus": False, "font.size": 10}
    )
    s = {
        (r["field"], int(r["time"]), r["metric"]): np.array(
            [float(r[k]) for k in ["value", "lo", "hi"]]
        )
        for r in read(OUT / "summary.csv")
        if r["zone"] == "0" and r["group"] == "-1"
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.76, bottom=0.21, wspace=0.25)
    fig.text(
        0.03,
        0.91,
        "合体の痕跡は MaNGA 相当の観測でどれだけ残るか",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.03,
        0.84,
        "TNG100-1   /   106 銀河・113 合体   /   中心部（恒星半質量半径の 0.5 倍以内）",
        color="#486273",
    )
    names = ["恒星密度", "恒星年齢", "金属量", "視線速度", "速度分散"]
    colors = ["#00796f", "#9b520b", "#9a4785", "#285dbc", "#64748b"]
    ax = axes[0]
    for i, field in enumerate(FIELDS):
        val, lo, hi = s[field, 4, "retained_pct"]
        ax.barh(4 - i, val, color=colors[i], height=0.52)
        ax.errorbar(
            val,
            4 - i,
            xerr=[[val - lo], [hi - val]],
            fmt="none",
            color="#222",
            capsize=4,
        )
        ax.text(hi + 0.9, 4 - i, f"{val:.1f}%", va="center")
    ax.set(
        yticks=range(5),
        yticklabels=names[::-1],
        xlim=(0, 42),
        xlabel="模擬観測の情報量 ÷ 同時点の理想値（%）",
    )
    ax.set_title("4 Gyr 後の情報残存率", loc="left")
    ax = axes[1]
    ax.axhline(0, color="#999", lw=0.8)
    for i, field in enumerate(FIELDS):
        y = [s[field, t, "mock_minus_rotate"][0] for t in TIMES]
        ax.plot(TIMES, y, "o-", lw=2, ms=4, color=colors[i], label=names[i])
    ax.set_title("位置の対応を崩すと失われる情報（0.001 bit）", loc="left")
    ax.set(xticks=TIMES, xlabel="合流からの経過時間（Gyr）")
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    ax.set_ylim(-0.65, 0.85)
    for a in axes:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="x" if a == axes[0] else "y", color="#e2e8ee")
    fig.text(
        0.03,
        0.045,
        "左の横線は銀河単位の95%区間。右は模擬観測と90度回転した対照地図の差。星の起源に関する情報量を測定。",
        fontsize=9,
        color="#486273",
    )
    fig.savefig(OUT / "observing.png", dpi=190)


if __name__ == "__main__":
    draw()
