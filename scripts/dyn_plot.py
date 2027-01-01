"""Figures for dynamical time, model comparison and matched radial measurements."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dyn_models import FIELDS, OUT, input_data, read
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update(
    {"font.family": "Hiragino Sans", "axes.unicode_minus": False, "font.size": 10}
)
names = ["恒星密度", "恒星年齢", "金属量", "視線速度", "速度分散"]
zones = ["0–0.5", "0.5–1", "1–2", "2–3"]
colors = ["#006862", "#3764a8", "#c34b24"]
labels = ["μ < 0.25", "0.25 ≦ μ < 0.5", "μ ≧ 0.5"]


def radial(group=-1):
    rows = [
        r
        for r in read(OUT / "zones.csv")
        if r["window"] == "4" and r["cut"] == "20" and int(r["group"]) == group
    ]
    z = {
        (r["field"], int(r["zone"]), float(r["target"])): float(r["mean"]) * 1000
        for r in rows
    }
    times = sorted({k[2] for k in z})
    cmap = LinearSegmentedColormap.from_list(
        "origin", ["#f4f3ef", "#93d5c8", "#217777", "#0d3544"]
    )
    cmap.set_under("#f7dfc8")
    fig, axes = plt.subplots(5, 1, figsize=(10.8, 10.2))
    for i, ax in enumerate(axes):
        vals = np.array(
            [[z[k, j, t] for t in times] for k in [FIELDS[i]] for j in range(4)]
        )
        ax.imshow(vals, aspect="auto", vmin=0, vmax=32, cmap=cmap)
        for j, u in np.ndindex(vals.shape):
            val = vals[j, u]
            ax.text(
                u,
                j,
                f"{val:.1f}",
                color="white" if val > 17 else "#12333b",
                ha="center",
                va="center",
            )
        ax.set_xticks(range(len(times)), [f"{t:g}" for t in times])
        ax.set_yticks(range(4), zones)
        ax.set_ylabel(names[i], labelpad=13)
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
    label = "全質量比" if group == -1 else labels[group]
    fig.suptitle(
        f"半径別にみた星の由来の情報量   ｜   {label}   {rows[0]['n']}合体",
        fontsize=16,
        y=0.987,
    )
    fig.text(
        0.5,
        0.946,
        "縦軸は投影半径 / 恒星半質量半径。単位は0.001 bit。薄橙は置換補正後の負値。",
        ha="center",
    )
    fig.supxlabel("合流からの経過時間（Gyr、目標時点）", fontsize=11)
    fig.tight_layout(rect=(0.012, 0.025, 0.99, 0.93), h_pad=1.0)
    fig.savefig(OUT / ("radial.png" if group == -1 else f"radial_{group}.png"), dpi=160)
    plt.close(fig)


def curves():
    info, y, x = input_data()
    mask = np.array([int(r["group"]) for r in info])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for i, ax in enumerate(axes.flat[:5]):
        for j in range(3):
            sel = mask == j
            t = np.median(x["dyn"][sel, :9], axis=0)
            a = 1000 * y[sel, :9, i].mean(0)
            ax.plot(np.log1p(t), a, "o-", color=colors[j], ms=4, lw=1.8)
        ticks = [0, 5, 10, 30, 100, 300]
        ax.set_xticks(np.log1p(ticks), ticks)
        ax.set_title(names[i])
        ax.set_ylim(0, 35)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    ax = axes.flat[5]
    ax.axis("off")
    for j, s in enumerate(labels):
        ax.text(
            0.01,
            0.85 - 0.15 * j,
            f"●   {s}   ({sum(mask == j)}件)",
            color=colors[j],
            transform=ax.transAxes,
            fontsize=12,
        )
    ax.text(
        0.01,
        0.08,
        "各点は同じ目標時点での群平均。\n横軸は各群の中央値。最初の点の間には\n保存出力がなく、線は補間。",
        transform=ax.transAxes,
        linespacing=1.6,
    )
    fig.suptitle("合流時の力学時間で規格化した情報量の推移", fontsize=16)
    fig.supxlabel("経過時間 / 合流時の力学時間（初期を拡大）", fontsize=11)
    fig.supylabel("半径帯を揃えた情報量（0.001 bit）", fontsize=11)
    fig.tight_layout(rect=(0.01, 0.03, 1, 0.96), h_pad=2.2)
    fig.savefig(OUT / "dynamical.png", dpi=165)
    plt.close(fig)


def gains():
    rows = [
        r
        for r in read(OUT / "gains.csv")
        if r["period"] == "post" and r["ratio"] == "-1" and r["field"] == "pooled"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for i, (ax, items, lab, title) in enumerate(
        zip(
            axes,
            [
                [
                    ("clock", "dyn", "ratio", "floor"),
                    ("clock", "integral", "ratio", "floor"),
                    ("grouping", "dyn", "mass", "floor"),
                    ("grouping", "dyn", "z", "floor"),
                    ("grouping", "dyn", "ratio", "floor"),
                ],
                [("shape", "elapsed", "ratio", k) for k in ["exp", "double", "power"]],
            ],
            [
                [
                    "合流時の力学時間",
                    "累積力学時間",
                    "恒星質量で2分",
                    "赤方偏移で2分",
                    "質量比で3分",
                ],
                ["単一指数", "二重指数＋残存", "べき乗＋残存"],
            ],
            ["時間軸と群分け", "減衰モデル"],
        )
    ):
        ax.axvline(0, color="#6a797e", lw=1, ls="--")
        for j, item in enumerate(items):
            r = next(
                r
                for r in rows
                if tuple(r[k] for k in ("contrast", "clock", "axis", "model")) == item
            )
            a, b, c = [float(r[k]) * 1000 for k in ["gain", "lo", "hi"]]
            ax.plot([b, c], [j, j], color="#217777", lw=2)
            ax.scatter([a], [j], color="#006862", zorder=4)
            ax.text(a, j - 0.2, f"{a:+.3f}", ha="center", fontsize=10)
        ax.set_ylim(len(lab) - 0.5, -0.65)
        ax.set_yticks(range(len(lab)), lab)
        ax.set_title(title, pad=12)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.supxlabel(
        "予測誤差の改善（0.001 bit）  正が改善、線は銀河単位の95%区間", fontsize=11
    )
    fig.tight_layout(rect=(0.01, 0.04, 0.99, 0.99), w_pad=2.8)
    fig.savefig(OUT / "gains.png", dpi=155)


if __name__ == "__main__":
    for g in [-1, 0, 1, 2]:
        radial(g)
    curves()
    gains()
