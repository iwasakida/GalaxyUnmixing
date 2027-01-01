import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from frontier_grid import FWHM, OUT, read
from matplotlib.patches import Rectangle


def draw():
    plt.rcParams.update(
        {"font.family": "Hiragino Sans", "axes.unicode_minus": False, "font.size": 10}
    )
    rows = read(OUT / "boundary.csv")
    gain = np.array([float(r["gain"]) for r in rows]).reshape(5, 5)
    lo = np.array([float(r["sim_lo"]) for r in rows]).reshape(5, 5)
    mae = np.array(
        [
            float(r["value"])
            for r in read(OUT / "recovery.csv")
            if r["metric"] == "mae" and r["model"] == "spatial"
        ]
    ).reshape(5, 5)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.9))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.245, top=0.76, wspace=0.23)
    fig.text(
        0.045,
        0.91,
        "合体時期の推定に、空間分布が役立つ観測条件",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.045,
        0.845,
        "TNG100-1   /   141 銀河・162 合体   /   合流直後・1・2・4 Gyr 後の 4 時点から推定",
        color="#45566e",
        fontsize=11,
    )
    for a, mat, title, cmap in zip(
        axes,
        [mae, gain],
        ["推定の平均絶対誤差（Gyr）  ↓", "空間分布による誤差の減少（Gyr）  ↑"],
        ["Blues_r", "BuGn"],
    ):
        im = a.imshow(mat, aspect="auto", cmap=cmap)
        a.set(
            xticks=range(5),
            xticklabels=["0", "0.25", "0.5", "1", "2"],
            yticks=range(5),
            yticklabels=FWHM,
            xlabel="測定誤差（基準の何倍か）",
        )
        a.set_title(title, pad=12, fontsize=12)
        a.tick_params(length=0, pad=6)
        a.spines[:].set_visible(False)
        for i, j in np.ndindex(5, 5):
            rgb = im.cmap(im.norm(mat[i, j]))
            color = "white" if rgb[1] < 0.54 else "#102436"
            val = f"{mat[i, j]:.3f}"
            if a == axes[1] and lo[i, j] <= 0:
                val += " *"
            a.text(j, i, val, ha="center", va="center", color=color, fontsize=11)
        a.add_patch(
            Rectangle((2.52, 0.52), 0.96, 0.96, fill=False, edgecolor="#ffad39", lw=2.5)
        )
    axes[0].set_ylabel("ぼけ幅 FWHM（kpc）")
    fig.text(
        0.045,
        0.093,
        "橙枠は基準条件（1.8 kpc、誤差 1 倍）。右図は物理量の平均を使うモデルと、空間分布も使うモデルの差。",
        fontsize=9,
    )
    fig.text(
        0.045,
        0.046,
        "*  25 条件の同時 95% 区間がゼロを含み、空間分布による改善を確認できなかった条件。",
        fontsize=9,
    )
    fig.savefig(OUT / "limits.png", dpi=180)


if __name__ == "__main__":
    draw()
