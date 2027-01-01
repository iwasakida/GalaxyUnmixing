"""Plot empirical cohort means, bootstrap intervals and fitted plateaus."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from track_fit import FIELDS, GROUPS, OUT, read

NAMES = ["恒星密度", "恒星年齢", "金属量", "視線速度", "速度分散"]
COLORS = ["#126864", "#345997", "#b44822"]
LABELS = ["μ < 0.25", "0.25 ≦ μ < 0.5", "μ ≧ 0.5"]
plt.rcParams.update({"font.family": "Hiragino Sans", "axes.unicode_minus": False})


def plot(window):
    means = read(OUT / "means.csv")
    models = read(OUT / "timescales.csv")
    fig, axes = plt.subplots(5, 3, figsize=(11, 11), sharex=True, sharey="row")
    for i, field in enumerate(FIELDS):
        for j, group in enumerate(GROUPS):
            ax = axes[i, j]

            def match(r, group=group, field=field):
                return (
                    r["method"] == "split"
                    and r["group"] == group
                    and r["field"] == field
                    and int(r["window"]) == window
                )

            points = list(filter(match, means))
            fit = next(filter(match, models))
            t, m, lo, hi = [
                np.array([float(r[k]) for r in points])
                for k in ["elapsed", "mean", "low", "high"]
            ]
            ax.fill_between(t, 1000 * lo, 1000 * hi, color=COLORS[j], alpha=0.14, lw=0)
            ax.plot(t, 1000 * m, "o-", lw=1.3, ms=3.6, color=COLORS[j])
            if fit["status"] == "resolved":
                tau = float(fit["tau"])
                grid = np.linspace(0, window, 200)
                line = float(fit["floor"]) + float(fit["excess"]) * np.exp(-grid / tau)
                ax.plot(grid, 1000 * line, "--", color="#263034", lw=1)
                label = f"τ = {tau:.2f} Gyr"
            else:
                label = "τ 未確定"
            ax.text(
                0.97,
                0.94,
                label,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
            )
            if i == 0:
                ax.set_title(
                    LABELS[j] + f"   ({fit['events']}件)", color=COLORS[j], pad=10
                )
            if not j:
                ax.set_ylabel(NAMES[i], labelpad=10)
            ax.set_xticks(np.arange(0, window + 1, window / 4))
            ax.set_xlim(-window * 0.025, window * 1.03)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
        axes[i, 0].set_ylim(bottom=0)
    fig.suptitle(
        f"同一合体の追跡  ｜  合流直後から{window} Gyrまで", fontsize=16, y=0.987
    )
    fig.text(
        0.5,
        0.955,
        "縦軸は星の由来の情報量（0.001 bit）   帯は銀河単位の95%区間   破線は減衰モデル",
        ha="center",
        fontsize=10,
    )
    fig.supxlabel("最初の合流出力からの時間（Gyr）", fontsize=11)
    fig.tight_layout(rect=(0.01, 0.03, 0.99, 0.946), w_pad=1.4, h_pad=1.35)
    fig.savefig(OUT / f"track_{window}.png", dpi=160)


def relative():
    rows = read(OUT / "retention.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.9), sharey=True)
    for i, field in enumerate(FIELDS):
        ax = axes.flat[i]
        ax.axhline(50, color="#818e93", ls="--", lw=1)
        for j, group in enumerate(GROUPS):
            points = [
                r
                for r in rows
                if r["method"] == "split"
                and r["field"] == field
                and r["group"] == group
                and r["window"] == "4"
            ]
            t, y = [
                np.array([float(r[k]) for r in points]) for k in ["target", "fraction"]
            ]
            ax.plot(np.log1p(4 * t), 100 * y, color=COLORS[j], marker="o", ms=4, lw=1.8)
        ticks = [0, 0.15, 0.3, 0.6, 1, 2, 4]
        ax.set_xticks(
            np.log1p(4 * np.array(ticks)), ["0", "0.15", "0.3", "0.6", "1", "2", "4"]
        )
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="y", alpha=0.16)
        ax.set_ylim(0, 106)
        ax.set_title(NAMES[i], pad=9, fontsize=13)
        ax.spines[:].set_visible(False)
    ax = axes.flat[5]
    ax.axis("off")
    for j, n in enumerate([29, 57, 76]):
        ax.text(
            0.03,
            0.85 - 0.15 * j,
            f"●  {LABELS[j]}   （{n}件）",
            color=COLORS[j],
            fontsize=13,
            transform=ax.transAxes,
        )
    ax.text(
        0.03,
        0.09,
        "破線は初期情報量の50%。\n初期の変化を見やすくするため\n横軸は早い時期を拡大。",
        transform=ax.transAxes,
        linespacing=1.6,
    )
    fig.suptitle(
        "合流直後の情報がどれだけ残るか   ｜   162件の合体を個別追跡", fontsize=16
    )
    fig.supxlabel("合流からの経過時間（Gyr、目標時点）", fontsize=11)
    fig.supylabel("平均情報量の残存率（%）", fontsize=11)
    fig.tight_layout(rect=(0.01, 0.02, 1, 0.966), w_pad=2, h_pad=2.2)
    fig.savefig(OUT / "relative.png", dpi=170)


if __name__ == "__main__":
    plot(4)
    plot(8)
    relative()
