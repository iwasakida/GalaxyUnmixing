"""Paired differences within samples and sensitivity to the merger definition."""

import numpy as np
import pandas as pd
from external_eval import bootstrap, interval
from reversal_data import DATA, OUT


def gaps(d, cols, group="major_post"):
    q = d.dropna(subset=[*cols, group])
    y = q[group].values == 1
    w = bootstrap(y, np.random.default_rng(2201), 4000)
    f = 100 * q[cols].values
    vals = w[0] @ f[y] - w[1] @ f[~y]
    return [
        {
            "key": k,
            "pos": sum(y),
            "neg": sum(~y),
            "positive": f[y, j].mean(),
            "negative": f[~y, j].mean(),
            **interval(vals[:, j]),
            **{
                "change_" + key: v
                for key, v in interval(vals[:, j] - vals[:, 0]).items()
            },
        }
        for j, k in enumerate(cols)
    ]


def run():
    d = pd.read_csv(DATA / "main.csv")
    s = pd.read_csv(DATA / "sim.csv")
    old = pd.read_csv(DATA / "legacy.csv")
    rows = []

    def add(name, frame, cols, group="major_post"):
        rows.extend([{"sample": name, **r} for r in gaps(frame, cols, group)])

    add(
        "population",
        d,
        [
            "fitmean",
            "miles_equal",
            "mastar_equal",
            "miles_area",
            "mastar_area",
            "miles_mass",
            "mastar_mass",
            "inner",
            "outer",
        ],
    )
    add("legacy", old, ["fitmean", "fixed", "relative"])
    add("sim", s, ["fitmean", "fixed", "ppxf"])
    for k in ["major_post", "any_post", "major_all", "any_all", "tidal"]:
        add("label_" + k, d, ["fitmean", "mastar_equal"], k)
    d["agree"] = d.major_post.where(d.major_post == d.major_all)
    add("agreement", d, ["fitmean"], "agree")
    for k in ["major_all", "any_all", "tidal"]:
        subset = d.dropna(subset=["major_post", k]).copy()
        add("same_" + k, subset, ["fitmean"])
        add("relabel_" + k, subset, ["fitmean"], k)
    for k in ["mu1", "mu2", "mu4", "strict2", "past2"]:
        for threshold in [0.1, 0.25, 0.33]:
            s["y"] = (s[k] >= threshold).astype(int)
            add(f"{k}_{threshold}", s, ["fitmean", "fixed", "ppxf"], "y")
    for k in ["major_all", "any_all", "tidal"]:
        # Hold the intersection of negatives fixed and vary the positive group.
        common = (d.major_post == 0) & (d[k] == 0)
        for choice in ["major_post", k]:
            add(
                "common_" + k + "_" + choice,
                d[common | (d[choice] == 1)],
                ["fitmean"],
                choice,
            )
    if (DATA / "scale.csv").exists():
        add(
            "scale", pd.read_csv(DATA / "scale.csv"), ["relative", "fixed", "in", "out"]
        )
    pd.DataFrame(rows).to_csv(OUT / "gaps.csv", index=False)


if __name__ == "__main__":
    run()
