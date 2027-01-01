"""Re-measure only changed images; retain the Step 23 random deviates."""

import functools
import operator
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from labelswap_morph import measure
from scene_inputs import DATA, DEST, PIX, ROOT, X, Y, extinction
from scipy.ndimage import gaussian_filter


def frame(raw, sid, v):
    s = gaussian_filter(raw, 1.4 / 0.396 / 2.35482, mode="constant")
    return s + np.random.default_rng([2301, sid, v]).normal(size=s.shape) * np.sqrt(
        0.025**2 + s * 0.005 / 4.7
    )


def render(task):
    t, others = task
    s, v = t["sid"], t["view"]
    with np.load(DATA / f"r_{s}.npz") as f:
        im = f["r"][v].astype(float)
    extra = np.zeros_like(im)
    for b in others:
        scale = b["re"] / 1.678
        extra += (
            b["flux"]
            * PIX**2
            / (2 * np.pi * scale**2)
            * np.exp(-np.hypot(X - b["x"], Y - b["y"]) / scale)
        )
    dusty = im * 10 ** (-0.4 * extinction(t["a"], t["r"]) * (6200 / 5500) ** (-0.7))
    cases = {"dust": dusty}
    if others:
        cases.update(near=im + extra, both=dusty + extra)
    return [
        dict(case=k, **measure((s, v, 1.4, 0.025), frame(x, s, v)))
        for k, x in cases.items()
    ]


if __name__ == "__main__":
    out = ROOT / "results/scene"
    out.mkdir(exist_ok=True)
    g = pd.read_csv(DEST / "inputs.csv")
    other = {
        k: f.to_dict("records")
        for k, f in pd.read_csv(DEST / "companions.csv").groupby(["sid", "view"])
    }
    with ProcessPoolExecutor(5) as pool:
        rows = list(
            pool.map(
                render,
                [
                    (t, other.get((t["sid"], t["view"]), []))
                    for t in g.to_dict("records")
                ],
                chunksize=4,
            )
        )
    pd.DataFrame(functools.reduce(operator.iadd, rows, [])).to_csv(
        out / "changed.csv", index=False
    )
