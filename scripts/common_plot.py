"""Common-fit estimates, radial contrasts and the H-beta diagnostic."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common_fetch import RES, ROOT


def plot():
    a = pd.read_csv(RES / "pairs.csv")
    y = pd.read_csv(RES / "young_pairs.csv")
    d = a.merge(y, on="plateifu", validate="one_to_one")
    assert len(d) == len(a) == len(y)
    hb = pd.read_csv(RES / "hb.csv").set_index("field").loc["real8p6_light"]
    t = pd.read_csv(RES / "summary.csv").query("subset=='all'").set_index("field")
    plt.rcParams.update(
        {
            "font.family": "Hiragino Sans",
            "font.size": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
        }
    )
    fig, ax = plt.subplots(1, 3, figsize=(14, 5.7))
    fig.subplots_adjust(left=0.124, right=0.973, bottom=0.3, top=0.72, wspace=0.65)
    ink = "#18334c"
    teal = "#007767"
    clay = "#b04320"
    fig.text(
        0.034,
        0.915,
        "同じ手法で測った恒星年齢の内外差",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.034,
        0.832,
        f"MaNGA と TNG100 の {len(d)} 組   /   中心（2 kpc 未満）− 外側（2〜4 kpc）   /   正の内外差は中心の星がより古いことを示す",
        color=ink,
        fontsize=11,
    )
    for x in ax:
        x.spines[["left", "right", "top"]].set_visible(False)
        x.tick_params(length=0, pad=6)
        x.grid(axis="x", color="#e4e9ec")
        x.axvline(0, ls="--", lw=0.8, color=ink)
        x.set_axisbelow(True)

    def point(x, field, j, color, marker):
        r = t.loc[field]
        np.testing.assert_allclose(r.value, d[field].mean(), atol=1e-7)
        x.errorbar(
            r.value,
            j,
            xerr=[[r.value - r.lo], [r.hi - r.value]],
            fmt=marker,
            ms=6,
            capsize=4,
            color=color,
            lw=1.6,
        )

    x, b, c = ax
    x.set_title("(a) 質量加重年齢の比較", loc="left", pad=12)
    for j, key in enumerate(["old_gap", "gap_8p6_age", "gap_24p6_age", "gap_8p0_age"]):
        point(x, key, 3 - j, teal if j == 1 else ink, "D" if j == 1 else "o")
    x.set(
        ylim=(-0.5, 3.5),
        yticks=range(4),
        yticklabels=["連続光補正なし", "24 年齢", "共通推定・8 年齢", "前回の推定"],
        xlabel="内外差の差  TNG − MaNGA（dex）",
    )
    b.set_title("(b) 重み付けによる違い", loc="left", pad=12)
    for tag, col, sym, dy, label in [
        ("real", clay, "o", 0.1, "MaNGA"),
        ("mock", ink, "s", -0.1, "TNG"),
    ]:
        point(b, tag + "8p6_age", 1 + dy, col, sym)
        point(b, tag + "8p6_light", dy, col, sym)
        b.plot([], [], sym, color=col, label=label)
    b.set(
        ylim=(-0.4, 1.63),
        yticks=[0, 1],
        yticklabels=["光度加重", "質量加重"],
        xlabel="年齢の内外差（dex）",
    )
    b.legend(frameon=False, ncol=2, loc="upper left", fontsize=9, columnspacing=1)
    c.set_title("(c) MaNGA の Hβ 輝線と年齢", loc="left", pad=12)
    c.axhline(0, color=ink, lw=0.8, ls="--")
    c.scatter(
        d.real_Hb, d.real8p6_light, color=clay, s=16, alpha=0.65, edgecolor="none"
    )
    c.set(
        xlabel="Hβ 残差等価幅  外側 − 中心（Å）", ylabel="光度加重年齢の内外差（dex）"
    )
    c.text(
        0.03,
        0.96,
        f"Spearman ρ = {hb.value:.2f}  (N = {int(hb.n)})",
        transform=c.transAxes,
        va="top",
        fontsize=9,
        bbox={"color": "white", "alpha": 0.88, "pad": 2},
    )
    fig.text(
        0.034,
        0.143,
        "(a,b) 点は平均、横線は銀河ペアを 3,000 回再抽出した各点の 95% 区間。TNG は 3 方向を平均。共通推定では 6 次の乗算多項式で連続光を補正。",
        fontsize=9,
        color=ink,
    )
    fig.text(
        0.034,
        0.081,
        "(c) 各点は実銀河 1 天体。Hβ の残差は恒星スペクトルを引いた後の輝線の強さで、正の横軸は外側で強いことを示す。",
        fontsize=9,
        color=ink,
    )
    fig.savefig(ROOT / "figures/common.pdf")
    fig.savefig(ROOT / "figures/common.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
