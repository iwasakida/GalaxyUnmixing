"""Figures for the time series, origin signal, and transfer diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from grad_fetch import DATA, OUT
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update(
    {
        "pdf.fonttype": 3,
        "font.family": "Hiragino Sans",
        "axes.unicode_minus": False,
        "font.size": 10,
    }
)
wet = "#00796b"
dry = "#a34d25"
ink = "#41596e"


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8ef")
    ax.tick_params(length=0, pad=5)


def curve(ax, d, key, label, color):
    ax.plot(
        d.time,
        d[key],
        marker="s" if color == dry else "o",
        ls="--" if color == dry else "-",
        color=color,
        label=label,
        ms=4,
    )
    ax.fill_between(d.time, d.lo, d.hi, color=color, alpha=0.12)


def evolution():
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.24, top=0.73, wspace=0.34)
    fig.text(
        0.035,
        0.91,
        "合流前後の金属量と、中心に残る若い星の分布",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.035,
        0.83,
        "TNG100-1  /  合体相手が最大恒星質量に達したときのガス割合で分類（20% 以上 108 件、20% 未満 54 件）",
        color=ink,
    )
    a, b, c = axes
    for ax in axes:
        style(ax)
    d = (
        pd.read_csv(OUT / "matched_summary.csv")
        .query("group=='all'")
        .set_index("field")
    )
    for i, (field, name, col) in enumerate(
        [("treated", "合体あり", ink), ("control", "対照群", "#8898aa")]
    ):
        r = d.loc[field]
        a.bar(i, r.value, color=col, width=0.55)
        a.errorbar(
            i,
            r.value,
            yerr=[[r.value - r.lo], [r.hi - r.value]],
            fmt="none",
            capsize=5,
            color="#122738",
        )
        a.text(i, -0.081, f"{r.value:+.3f}", ha="center", color=col, weight="bold")
    a.set(
        xticks=[0, 1],
        xticklabels=["合体あり", "対照群"],
        ylim=(-0.09, 0.015),
        ylabel="中心と外側の差の変化（dex）",
    )
    a.axhline(0, color="#535d69", lw=0.7)
    a.set_title("金属量の内外差の変化（161 組）", loc="left", pad=13)
    effects = pd.read_csv(OUT / "effects.csv").query("cut==.2")
    for group, col, name in [("wet", wet, "ガス多"), ("dry", dry, "ガス少")]:
        q = effects[effects.group == group]
        curve(b, q[q.field == "all_age"], "value", name, col)
    b.axhline(0, color="#677787", ls="--", lw=1)
    b.set_title("恒星年齢の内外差（162 件）", loc="left", pad=13)
    b.set(ylabel="中心 − 外側（dex）", xlabel="合流後の時間（Gyr）", xticks=range(5))
    b.legend(frameon=False, loc="lower right")
    d = pd.read_csv(OUT / "bands.csv").query("field=='all_age'")
    curve(c, d, "adjusted", "", ink)
    c.axhline(0, color="#677787", ls="--", lw=1)
    c.set_title("質量・時代・質量比で調整した群間差", loc="left", pad=13)
    c.set(
        ylabel="ガス多 − ガス少（dex）", xlabel="合流後の時間（Gyr）", xticks=range(5)
    )
    fig.text(
        0.035,
        0.088,
        "左は合流の約 0.63 Gyr 前から合流直後までの変化。中央の負値は中心の星が外側より若いことを示す。",
        color=ink,
        fontsize=9,
    )
    fig.text(
        0.035,
        0.04,
        "左・中央は平均と銀河単位の 95% 区間。右は同じ銀河に属する合体をまとめて再抽出した 9 時点の同時 95% 区間。",
        color=ink,
        fontsize=9,
    )
    for tag, ax in zip("abc", axes):
        ax.text(-0.13, 1.09, f"({tag})", transform=ax.transAxes, fontsize=9)
    fig.savefig(OUT / "evolution.png", dpi=185)
    return fig


def memory():
    d = pd.read_csv(OUT / "memory.csv").query("cut==.2 and mode=='ideal'")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.07, right=0.975, bottom=0.22, top=0.72, wspace=0.23)
    fig.text(
        0.035,
        0.90,
        "星の出身銀河を見分ける情報はどれだけ残るか",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.035,
        0.81,
        "113 合体の中心部  /  理想条件  /  ガス多 64 件・ガス少 49 件  /  単位 0.001 bit",
        color=ink,
    )
    for ax, f, title in zip(
        axes, ["density", "Z", "v"], ["恒星密度", "恒星金属量", "視線速度"]
    ):
        style(ax)
        for group, col, label in [("wet", wet, "ガス多"), ("dry", dry, "ガス少")]:
            curve(ax, d[(d.field == f) & (d.group == group)], "mean", label, col)
        ax.set(
            title=title, xlabel="合流後の時間（Gyr）", xticks=range(5), ylim=(0, None)
        )
    axes[-1].legend(frameon=False)
    fig.text(
        0.035,
        0.045,
        "点は平均、帯は銀河単位の 95% 区間。縦軸の範囲はパネルごとに異なる。合流直後の記録間隔は約 0.15 Gyr。この間隔より短い減衰は分解できない。",
        fontsize=9,
        color=ink,
    )
    for tag, ax in zip("abc", axes):
        ax.text(-0.13, 1.09, f"({tag})", transform=ax.transAxes, fontsize=9)
    fig.savefig(OUT / "origin.png", dpi=175)
    return fig


def shift():
    d = pd.read_csv(OUT / "radial_with_zoo.csv")
    x = pd.read_csv(DATA / "projected.csv").query("noise=='floor'")
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.5))
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.22, top=0.75, wspace=0.32)
    fig.text(
        0.035, 0.91, "実銀河に適用したときの分布のずれ", fontsize=18, weight="bold"
    )
    fig.text(
        0.035,
        0.83,
        "MaNGA 246 天体  /  TNG100 の模擬観測 420 銀河  /  中心 2 kpc と 2〜4 kpc の差を使用",
        color=ink,
    )
    a, b = axes
    for ax in axes:
        style(ax)
    a.scatter(x.age_contrast, x.Z_contrast, s=7, c=ink, alpha=0.2, label="模擬観測")
    a.scatter(
        d.age_contrast, d.Z_contrast, marker="^", s=14, c=dry, alpha=0.75, label="MaNGA"
    )
    a.set(xlabel="恒星年齢の内外差（dex）", ylabel="金属量の内外差（dex）")
    a.legend(frameon=False)
    dist = d[["distance_floor", "distance_catalog"]].max(axis=1)
    b.scatter(
        dist, d.worst_percentile, s=14, c=np.where(d.in_support, wet, dry), alpha=0.75
    )
    b.axhline(80, color=ink, ls="--", lw=1)
    b.axvline(1, color=ink, ls="--", lw=1)
    b.fill_between([0, 1], 80, 100, color=wet, alpha=0.10)
    b.text(0.5, 91, "0 件", color=wet, ha="center")
    b.set(
        ylim=(0, 100),
        xlim=(0, max(dist) * 1.04),
        xlabel="学習標本との距離（1 以下が対象）",
        ylabel="4 通りの順位の最低値（百分位）",
    )
    fig.text(
        0.035,
        0.05,
        "右上の高得点でも学習範囲外の天体は保留。左上の選定領域を満たした天体は 0 件。順位は合体確率を表さない。",
        color=ink,
        fontsize=9,
    )
    for tag, ax in zip("abc", axes):
        ax.text(-0.13, 1.09, f"({tag})", transform=ax.transAxes, fontsize=9)
    fig.savefig(OUT / "shift.png", dpi=175)
    return fig


if __name__ == "__main__":
    folder = OUT.parents[1] / "figures"
    folder.mkdir(exist_ok=True)
    with PdfPages(folder / "gradients.pdf") as pdf:
        for plot in (evolution, memory, shift):
            fig = plot()
            pdf.savefig(fig)
            plt.close(fig)
