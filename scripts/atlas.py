"""Visualize actual stellar membership maps. Display smoothing only; raw maps stay unchanged."""

import csv
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from dev import DEV, IDS, ROOT
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.ndimage import gaussian_filter

font = next(Path("/System/Library/Fonts").glob("*角* W4.ttc"))
font_manager.fontManager.addfont(font)
mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=font).get_name(),
        "axes.unicode_minus": False,
        "font.size": 11,
        "text.color": "#e9edf4",
        "axes.facecolor": "#080f1b",
        "figure.facecolor": "#0b1322",
        "savefig.facecolor": "#0b1322",
        "axes.edgecolor": "#35435b",
        "xtick.color": "#b5c4d6",
        "ytick.color": "#b5c4d6",
    }
)
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
C = ["#8d9fb9", "#ffb449", "#43d6eb", "#bf94f4", "#f36e89"]
NAMES = ["主枝", "供給元 1", "供給元 2", "その他の供給元", "不明"]
COLORS = np.array([mpl.colors.to_rgb(c) for c in C])


def flag(sid):
    selection = ROOT / "results/selection.csv"
    if not selection.exists():
        return ""
    with selection.open() as f:
        row = next(row for row in csv.DictReader(f) if int(row["sid"]) == sid)
    return " ※" if row["decision"] == "coverage" else ""


def load(sid, view):
    with h5py.File(DEV / f"derived/maps_{sid}.h5") as f:
        m = f[view + "/components"][:]
        r = f.attrs["radius_kpc"]
        when = f["merger_lookback_gyr"][:]
    if len(m) < 4:
        m = np.pad(m, ((0, 4 - len(m)), (0, 0), (0, 0)))
    grouped = np.stack([m[0], m[2], m[3], m[4:].sum(0), m[1]])
    return grouped, r, when


def stamp(ax, r, view):
    ax.set_xticks([])
    ax.set_yticks([])
    unit = next(x for x in [50, 20, 10, 5, 2, 1, 0.5, 0.2] if x < r * 0.65)
    ax.plot([-0.87 * r, -0.87 * r + unit], [-0.84 * r] * 2, color="white", lw=2)
    ax.text(0.065, 0.12, f"{unit:g} kpc", fontsize=9, transform=ax.transAxes)
    ax.text(
        0.94,
        0.06,
        view.upper(),
        ha="right",
        fontsize=9,
        color="#cbd6e7",
        transform=ax.transAxes,
    )
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)


def blended(m):
    frac = m / np.maximum(m.sum(0), 1e-12)
    intensity = np.clip(np.log10(1 + m.sum(0) / 1e5) / 4.3, 0, 1)
    return np.einsum("cyx,cr->yxr", frac, COLORS) * intensity[:, :, None]


def legend(fig, y):
    for i, name in enumerate(NAMES):
        fig.text(
            [0.055, 0.21, 0.38, 0.55, 0.81][i], y, "● " + name, color=C[i], fontsize=12
        )


def detail(sid, view):
    maps, r, when = load(sid, view)
    pixel = (r / 32) ** 2
    dens = gaussian_filter(maps, (0, 1, 1)) / pixel
    frac = maps.sum((1, 2)) / maps.sum()
    fig = plt.figure(figsize=(15, 9))
    fig.text(0.045, 0.93, "合体した銀河の星は、今どこにあるか", fontsize=24)
    fig.text(
        0.045,
        0.878,
        f"TNG100-1    /    z = 0    /    SubfindID {sid}    /    {view.upper()} 投影     •     半径 {r:.1f} kpc の球内"
        + ("    /    参考図（全体の照合基準未達）" if flag(sid) else ""),
        color="#bbcbdd",
        fontsize=13,
    )
    legend(fig, 0.82)
    bounds = (-r, r, -r, r)
    ax = fig.add_axes([0.04, 0.205, 0.345, 0.56])
    ax.imshow(blended(dens), origin="lower", extent=bounds, interpolation="bilinear")
    stamp(ax, r, view)
    ax.set_title("全成分を重ねた分布", pad=9, fontsize=13)
    for i, k in enumerate([1, 2, 3, 4]):
        ax = fig.add_axes([0.40 + 0.148 * i, 0.43, 0.136, 0.31])
        cmap = LinearSegmentedColormap.from_list("single", ["#080f1b", C[k], "#fff5dc"])
        ax.imshow(
            dens[k],
            norm=LogNorm(1e5, 1e10),
            cmap=cmap,
            origin="lower",
            extent=bounds,
            interpolation="bilinear",
        )
        ax.contour(
            dens.sum(0),
            levels=[1e7, 1e8, 1e9],
            colors="#d9e3f6",
            linewidths=0.6,
            alpha=0.55,
            origin="lower",
            extent=bounds,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            f"{NAMES[k]}   {frac[k] * 100:.2f}%", color=C[k], pad=10, fontsize=11
        )
        if k <= 2 and k <= len(when):
            lo, hi = when[k - 1] * 10
            ax.set_xlabel(
                f"合流は {lo:.1f}〜{hi:.1f} 億年前", color="#c9d4e3", fontsize=10
            )
    fig.text(0.405, 0.385, "投影半径ごとの恒星質量の内訳", fontsize=13)
    ax = fig.add_axes([0.433, 0.17, 0.535, 0.18])
    y, x = np.indices((64, 64))
    rr = np.hypot(x - 31.5, y - 31.5) * r / 32
    edges = np.linspace(0, r, 13)
    m = np.stack([np.histogram(rr, edges, weights=z)[0] for z in maps])
    bottom = np.zeros(12)
    for vals, c in zip(m, C):
        pct = 100 * vals / np.maximum(m.sum(0), 1)
        ax.bar(
            (edges[1:] + edges[:-1]) / 2,
            pct,
            width=r / 12 * 0.92,
            bottom=bottom,
            color=c,
        )
        bottom += pct
    ax.set(
        xlim=(0, r),
        ylim=(0, 100),
        yticks=[0, 50, 100],
        yticklabels=["0%", "50%", "100%"],
        xlabel="投影半径（kpc）",
    )
    ax.xaxis.label.set_color("#c5d3e2")
    fig.text(
        0.048,
        0.09,
        "供給元の順位は球内の寄与質量順。割合は主枝を含む球内の全恒星質量を分母とする。重ね図は成分の質量比で混色し、明るさで面密度を示す。",
        fontsize=10,
        color="#abbcd3",
    )
    fig.text(
        0.048,
        0.05,
        "各成分図は共通の対数尺度（10⁵〜10¹⁰ 太陽質量 / kpc²）。白線は全恒星の等面密度線。表示のみ幅 1 画素（標準偏差）で平滑化。",
        fontsize=10,
        color="#abbcd3",
    )
    fig.savefig(FIG / f"{sid}_{view}.png", dpi=120)
    plt.close(fig)


def overview(ids):
    fig = plt.figure(figsize=(14, 19))
    fig.text(0.048, 0.952, "現在の銀河に残る合体の痕跡", fontsize=26)
    fig.text(
        0.048,
        0.925,
        "TNG100-1    /    z = 0    /    XY 投影     •     開発用20銀河を恒星質量の小さい順に配置",
        fontsize=14,
        color="#b2c5d9",
    )
    legend(fig, 0.896)
    for i, sid in enumerate(ids):
        m, r, _ = load(sid, "xy")
        dens = gaussian_filter(m, (0, 1, 1)) / (r / 32) ** 2
        ax = fig.add_axes(
            [0.04 + (i % 4) * 0.236, 0.728 - (i // 4) * 0.167, 0.215, 0.141]
        )
        ax.imshow(
            blended(dens),
            origin="lower",
            extent=(-r, r, -r, r),
            interpolation="bilinear",
        )
        stamp(ax, r, "xy")
        ax.set_title(
            f"{sid}{flag(sid)}     合体由来 {100 * m[1:4].sum() / m.sum():.1f}%",
            fontsize=11,
            pad=6,
        )
    fig.text(
        0.05,
        0.038,
        "各銀河の恒星半質量半径の3倍以内。色は画素ごとの質量比、明るさは対数面密度。各銀河で供給元を寄与質量順に色分け。",
        fontsize=11,
        color="#bdcee1",
    )
    fig.text(
        0.05,
        0.019,
        "合体由来は直接合流した副枝とその祖先に照合した恒星の合計。※ は照合基準未達の参考図。表示のみ標準偏差1画素で平滑化。",
        fontsize=11,
        color="#bdcee1",
    )
    fig.savefig(FIG / "overview.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    chosen = list(map(int, sys.argv[1:])) or IDS
    for sid in chosen:
        for view in ["xy", "yz", "zx"]:
            detail(sid, view)
    if len(chosen) == 20:
        mass = {
            int(r["sid"]): float(r["stellar_mass_msun"])
            for r in csv.DictReader((ROOT / "splits/galaxies.csv").open())
        }
        overview(sorted(chosen, key=mass.get))
