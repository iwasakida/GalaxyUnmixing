"""Sensitivity to individual observations and to coarsened, exact balance."""

import numpy as np
import pandas as pd
from external_eval import interval
from reversal_balance import normalized_weights
from reversal_data import DATA, OUT


def run():
    q = (
        pd.read_csv(DATA / "main.csv")
        .dropna(subset=["major_post"])
        .reset_index(drop=True)
    )
    y = q.major_post.values == 1
    f = q[["fitmean", "mastar_equal"]].values * 100
    x = q[["logM", "z", "psf_over_re", "ba", "sersic", "ha_in", "ha_out"]].values
    x = np.column_stack([np.ones(len(y)), (x - x.mean(0)) / x.std(0)])
    w = np.vstack(
        [normalized_weights(x, y, c) for c in np.array_split(1 - np.eye(len(y)), 8)]
    )
    out = q[["plateifu", "major_post", "sersic", "ha_ew_inner", "ha_ew_outer"]].copy()
    out[["omit_miles", "omit_mastar"]] = w @ f
    out["signed_weight"] = normalized_weights(x, y, np.ones((1, len(x))))[0]
    out.to_csv(OUT / "influence.csv", index=False)
    # Equal strata in both groups, weighting each by the smaller count.
    result = []
    for method, flags in [
        ("shape", [q.sersic <= 2, q.sersic <= 3]),
        (
            "shape_ha",
            [q.sersic <= 2, q.sersic <= 3, q.ha_ew_inner >= 3, q.ha_ew_outer >= 3],
        ),
    ]:
        rng = np.random.default_rng(2210)
        val = np.zeros((4001, 2))
        n = 0
        for ids in q.groupby(flags).indices.values():
            pos = ids[y[ids]]
            neg = ids[~y[ids]]
            size = min(len(pos), len(neg))
            if size < 5:
                continue
            n += size
            for idx, sign in [(pos, 1), (neg, -1)]:
                weights = np.vstack(
                    [
                        np.ones(len(idx)),
                        rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), 4000),
                    ]
                )
                val += sign * size * (weights @ f[idx]) / len(idx)
        assert n > 0
        for j, field in enumerate(["miles", "mastar"]):
            result.append(
                {
                    "method": method,
                    "field": field,
                    "min_count_sum": n,
                    **interval(val[:, j] / n),
                }
            )
    pd.DataFrame(result).to_csv(OUT / "coarse.csv", index=False)


if __name__ == "__main__":
    run()
