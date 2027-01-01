"""Time dependence, joint strata and robustness of the measured signals."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from memory_bits import FIELDS
from memory_events import OUT, read, save

plt.rcParams.update(
    {"font.family": "Hiragino Sans", "axes.unicode_minus": False, "font.size": 10}
)
names = ["恒星密度", "恒星年齢", "金属量", "視線速度", "速度分散"]
times = ["0–2", "2–4", "4–6", "6–8", "8以上"]
ratios = ["μ < 0.25", "0.25 ≦ μ < 0.5", "μ ≧ 0.5"]


def lookup(prefix):
    return {
        (r["field"], int(r["time_bin"]), int(r["ratio_bin"])): r
        for r in read(OUT / f"{prefix}bins.csv")
    }


def grid(prefix):
    tab = lookup(prefix)
    cmap = LinearSegmentedColormap.from_list(
        "bits", ["#f6f4ea", "#9cdad1", "#218384", "#083747"]
    )
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.4))
    for k, ax in enumerate(axes.flat):
        data = np.array(
            [
                [
                    float(tab[FIELDS[k % 5], i, j]["mean" if k < 5 else "n"])
                    for i in range(5)
                ]
                for j in range(3)
            ]
        )
        if k < 5:
            data *= 1000
        ax.imshow(
            data,
            aspect="auto",
            vmin=0,
            vmax=28 if k < 5 else 34,
            cmap=cmap if k < 5 else "Blues",
        )
        for j, i in np.ndindex(data.shape):
            x = data[j, i]
            ax.text(
                i,
                j,
                f"{x:.1f}" if k < 5 else str(int(x)),
                ha="center",
                va="center",
                color="white" if x > (16 if k < 5 else 19) else "#0c2933",
                fontsize=11,
            )
        ax.set_xticks(range(5), times)
        ax.set_yticks(range(3), ratios)
        ax.set_title((names + ["合体件数"])[k], pad=7)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    fig.suptitle(
        ("恒星を二分した検証" if prefix else "主解析")
        + "   ｜   同じ半径帯での星の由来の情報量（千分の1 bit）",
        fontsize=15,
    )
    fig.text(
        0.5,
        0.025,
        "合体からの経過時間（Gyr）     ／     μ は小さい方の恒星質量 ÷ 大きい方の恒星質量。各セルは合体ごとの平均。",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.97), h_pad=1.4)
    fig.savefig(OUT / f"{prefix}grid.png", dpi=155)


def trends():
    tabs = [lookup(p) for p in ("", "split_")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat[:5]):
        for j, tab in enumerate(tabs):
            rows = [tab[FIELDS[k], i, -1] for i in range(5)]
            y, lo, hi = [
                np.array([float(r[key]) * 1000 for r in rows])
                for key in ("mean", "low", "high")
            ]
            ax.errorbar(
                np.arange(5) + 0.13 * j - 0.065,
                y,
                yerr=[y - lo, hi - y],
                marker="o",
                ms=4,
                color=["#12626c", "#c2501d"][j],
                capsize=3,
                lw=1.7,
                elinewidth=1,
            )
        ax.set_xticks(range(5), times)
        ax.set_title(names[k])
        ax.set_ylim(0, 30)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelbottom=True)
    ax = axes[1, 2]
    ax.axis("off")
    for y, c, s in [
        (0.83, "#12626c", "同じ星で作図・判定"),
        (0.65, "#c2501d", "別の星で作図・判定"),
    ]:
        ax.text(0.03, y, "●  " + s, color=c, fontsize=13, transform=ax.transAxes)
    ax.text(
        0.03,
        0.13,
        "縦線は銀河単位の95%区間。\n各時間帯の合体件数は左から\n62、61、64、45、59件。",
        linespacing=1.7,
        transform=ax.transAxes,
    )
    fig.suptitle("現在の物理量から星の由来をどれだけ区別できるか", fontsize=16)
    fig.supxlabel("合体からの経過時間（Gyr）", fontsize=11)
    fig.supylabel("半径帯を揃えた情報量（千分の1 bit）", fontsize=11)
    fig.tight_layout(rect=(0.01, 0.025, 1, 0.97))
    fig.savefig(OUT / "time.png", dpi=155)


def contrasts():
    out = []
    for name in ("bits", "split_bits"):
        rows = read(OUT / f"{name}.csv")
        time, mu = [np.array([float(r[k]) for r in rows]) for k in ("time", "mu")]
        ids, ix = np.unique([r["sid"] for r in rows], return_inverse=True)
        vals = np.array([[float(r[k]) for k in FIELDS] for r in rows])
        weights = np.random.default_rng(46).multinomial(
            len(ids), np.full(len(ids), 1 / len(ids)), size=10000
        )[:, ix]
        for desc, a, b in [
            ("old-minus-recent", time >= 8, time < 2),
            ("high-minus-low", mu >= 0.5, mu < 0.25),
        ]:
            draws = np.average(vals[a], axis=0) - np.average(vals[b], axis=0)
            boot = (
                weights[:, a] @ vals[a] / weights[:, a].sum(1)[:, None]
                - weights[:, b] @ vals[b] / weights[:, b].sum(1)[:, None]
            )
            lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
            for j, k in enumerate(FIELDS):
                out.append(
                    {
                        "method": name,
                        "contrast": desc,
                        "field": k,
                        "diff": draws[j],
                        "low": lo[j],
                        "high": hi[j],
                    }
                )
    save(OUT / "contrasts.csv", out)


if __name__ == "__main__":
    contrasts()
    grid("")
    grid("split_")
    trends()
