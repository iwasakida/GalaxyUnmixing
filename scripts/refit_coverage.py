"""Relax coverage only where the 98 percent cut removes pixels."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from refit_eval import DATA, OUT, interval, library, measures, weights, window
from refit_fit import GOOD, fit


def alternate(r):
    pid, _z = r
    with np.load(DATA / f"fit_{pid}.npz") as a:
        if (a["counts"] == GOOD.sum()).all():
            return a["weights"]
    fit(r, 0.80, "wide_")
    with np.load(DATA / f"wide_{pid}.npz") as a:
        return a["weights"]


def run():
    t = pd.read_csv(OUT / "observed.csv")
    with ProcessPoolExecutor(4) as pool:
        grid = np.array(
            list(
                pool.map(
                    alternate, t[["plateifu", "z"]].itertuples(index=False, name=None)
                )
            )
        )
    t["relaxed"] = grid[:, :, window(10 ** library()[0])].sum(2).mean(1)
    t[["plateifu", "quality", "ppxf", "relaxed"]].to_csv(
        OUT / "relaxed.csv", index=False
    )
    rows = []
    for name, d in [
        ("wide", t.dropna(subset=["relaxed"])),
        ("common", t.dropna(subset=["relaxed", "ppxf"])),
    ]:
        for col in ["fixed", "relaxed"]:
            v = measures(d[col], d.major_post, weights(d, 2504))
            rows.append(
                dict(
                    group=name,
                    field=col,
                    n=len(d),
                    pos=d.major_post.sum(),
                    **interval(v[0]),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "coverage.csv", index=False)


if __name__ == "__main__":
    run()
