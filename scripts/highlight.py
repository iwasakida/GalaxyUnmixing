"""Compare the three main donors in 350843 at fixed color scale and true 3D radii."""

import itertools

import h5py
import numpy as np
from atlas import DEV, FIG, LogNorm, gaussian_filter, plt, stamp

sid = 350843
root = DEV / "derived"
with h5py.File(root / f"maps_{sid}.h5") as f:
    key = f["donor_id"][:3]
    time = f["merger_lookback_gyr"][:3]
    radius = f.attrs["radius_kpc"]
    grid = f["xy/components"][:]
with (
    h5py.File(root / f"stars_{sid}.h5") as s,
    h5py.File(root / f"origins_{sid}.h5") as o,
):
    r = np.linalg.norm(s["xyz_kpc"][:], axis=1)
    mass = s["mass_msun"][:]
    donor = o["donor_id"][:]
    half = s.attrs["rhalf_kpc"]
assert np.isclose(radius, 3 * half)
bands = np.arange(4) * half
whole = np.histogram(r, bins=bands, weights=mass)[0]
fig = plt.figure(figsize=(13, 9.3))
fig.text(0.055, 0.931, "銀河の中心と外側で、星の主な供給元が入れ替わる", fontsize=22)
fig.text(
    0.056,
    0.881,
    f"TNG100-1   /   銀河 350843   /   z = 0       半径 {radius:.1f} kpc 以内の恒星を、合流した銀河ごとに表示",
    color="#b6c8db",
    fontsize=12,
)
colors = ["#ffb449", "#43d6eb", "#bf94f4"]
ax = fig.add_axes([0.096, 0.138, 0.807, 0.206])
for i, k in enumerate(key):
    label = f"供給元 {i + 1}"
    sub = fig.add_axes([0.04 + 0.289 * i, 0.48, 0.276, 0.34])
    m = gaussian_filter(grid[i + 2], 1) / (radius / 32) ** 2
    img = sub.imshow(
        m,
        norm=LogNorm(1e5, 1e10),
        origin="lower",
        extent=(-radius, radius, -radius, radius),
        cmap="magma",
        interpolation="bilinear",
    )
    stamp(sub, radius, "xy")
    sub.set_title(
        label + "    %.1f%%" % (100 * grid[i + 2].sum() / grid.sum()),
        fontsize=13,
        color=colors[i],
        pad=9,
    )
    sub.set_xlabel(
        "合流は {:.1f}〜{:.1f} 億年前".format(*tuple(time[i] * 10)), color="#b6c8db"
    )
    y = (
        100
        * np.histogram(r[donor == k], bins=bands, weights=mass[donor == k])[0]
        / whole
    )
    bars = ax.bar(
        np.arange(3) + (i - 1) * 0.235, y, width=0.215, color=colors[i], label=label
    )
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=11)
cax = fig.add_axes([0.916, 0.495, 0.013, 0.302])
fig.colorbar(img, cax=cax)
cax.set_title("面密度", fontsize=10, pad=10)
ax.set_ylim(0, 41)
ax.set_xlim(-0.48, 2.48)
ax.set_xticks(
    np.arange(3), [f"{a:.1f}〜{b:.1f} kpc" for a, b in itertools.pairwise(bands)]
)
ax.set_yticks([0, 10, 20, 30, 40], [f"{i}%" for i in [0, 10, 20, 30, 40]])
ax.grid(axis="y", color="#263548")
ax.set_axisbelow(True)
fig.text(
    0.06, 0.376, "中心からの距離別にみた、各供給元が占める恒星質量の割合", fontsize=14
)
fig.text(
    0.06,
    0.066,
    "上段は XY 投影の恒星面密度（太陽質量 / kpc²）。数値は球全体に対する寄与率。画像のみ標準偏差 1 画素で平滑化。",
    color="#b6c8db",
    fontsize=10,
)
fig.text(
    0.06,
    0.032,
    "下段は 3 次元距離から集計。各区間にある全恒星の質量を 100% とし、供給元の上位 3 個を表示。",
    color="#b6c8db",
    fontsize=10,
)
fig.savefig(FIG / "350843_radii.png", dpi=150)
