"""Plot the frozen contrasts, with paired bootstrap intervals."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit_size import read
from matplotlib.font_manager import fontManager
from size_sample import OUT

font = next((f.name for f in fontManager.ttflist if "Hiragino Sans" == f.name), None)
if font:
    plt.rcParams["font.family"] = font
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
rows = read("count_metrics.csv")
for ax, group, title in zip(
    axes, ["all", "matched"], ["独立評価   55銀河", "質量・半径を揃えた   5組"]
):
    _, rad, full = [r for r in rows if r["sample"] == group]
    ax.set_title(title, fontsize=13, pad=14)
    ax.axvline(0, color="#697984", lw=1, ls="--")
    for y, (r, k, c) in enumerate(
        [
            (full, "control", "#006C72"),
            (rad, "control", "#3966A4"),
            (full, "radial", "#A55B25"),
        ]
    ):
        v, lo, hi = [float(r[k + "_" + s]) for s in ("gain", "low", "high")]
        ax.plot([lo, hi], [y, y], color=c, lw=2.5)
        ax.scatter([v], [y], color=c, s=42, zorder=4)
        ax.text(v, y - 0.2, f"{v:+.3f}", ha="center", color=c, fontsize=10)
    ax.set_yticks(
        [0, 1, 2], ["空間分布を追加", "半径分布のみ追加", "半径分布に方位情報を追加"]
    )
    ax.set_xticks([-0.06, -0.03, 0, 0.03, 0.06])
    ax.set_xlim(-0.07, 0.07)
    ax.set_ylim(2.45, -0.55)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
fig.supxlabel(
    "Brierスコアの改善幅（右ほど改善）   線は95%ブートストラップ区間", fontsize=11
)
fig.tight_layout()
fig.savefig(OUT / "size.png", dpi=160)
