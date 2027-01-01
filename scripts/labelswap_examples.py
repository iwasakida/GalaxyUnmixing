"""Four deterministic scientific cutouts with the same intensity mapping."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labelswap_render import OUT, ROOT, image


def run():
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )
    q = (
        pd.read_csv(OUT / "predictions.csv")
        .query("case=='main' and good")
        .dropna(subset=["median"])
    )
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 2.5))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.19, wspace=0.08)
    for ax, (u, v) in zip(axes, [(1, 1), (1, 0), (0, 1), (0, 0)]):
        t = q[((q.mu2 >= 0.25) == u) & (q["median"] == v)]
        r = t.loc[(t.sn - t.sn.median()).abs().idxmin()]
        sid, view = int(r.sid), int(r.view)
        a = image(sid, view)
        ax.imshow(
            np.arcsinh(a / 0.05),
            vmin=-0.6,
            vmax=5,
            cmap="gray",
            origin="lower",
            interpolation="nearest",
        )
        ax.plot([9, 9 + 10 / 0.396], [9, 9], lw=1.3, c="white")
        ax.set_title("Tree " + ["−", "+"][u] + "   Image " + ["−", "+"][v])
        ax.set_xlabel(f"{sid}   /   {view}")
        ax.set_xticks([])
        ax.set_yticks([])
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"figures/labelswap_examples.{ext}", dpi=250)


if __name__ == "__main__":
    run()
