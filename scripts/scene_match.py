"""Pair the two MaNGA cohorts within class, without using the outcome."""

import numpy as np
import pandas as pd
from scene_eval import DEST, OUT, ROOT, real
from scipy.optimize import linear_sum_assignment


def run():
    a = (
        real()
        .rename(columns={"sid": "plateifu"})
        .merge(
            pd.read_csv(ROOT / "results/external/labels.csv")[
                ["plateifu", "logM", "z"]
            ],
            validate="1:1",
        )
    )
    b = (
        pd.read_csv(OUT / "real.csv")[["plateifu", "median", "major_post"]]
        .merge(
            pd.read_csv(ROOT / "data/reversal/scale.csv")[["plateifu", "fixed"]],
            validate="1:1",
        )
        .merge(
            pd.read_csv(ROOT / "data/reversal/main.csv")[["plateifu", "logM", "z"]],
            validate="1:1",
        )
    )
    pairs = []
    rows = []
    for key, k in [("image", "median"), ("catalog", "major_post")]:
        deltas = []
        for label in [1, 0]:
            x = a[a[key] == label]
            y = b[b[k] == label]

            def coord(t):
                return t[["logM", "z"]].values / [0.1, 0.01]

            d = abs(coord(x)[:, None, :] - coord(y)[None, :, :])
            i, j = linear_sum_assignment(np.where(d.max(2) <= 1, (d**2).sum(2), 1e5))
            ok = d[i, j].max(1) <= 1
            l = x.iloc[i[ok]].reset_index(drop=True)
            r = y.iloc[j[ok]].reset_index(drop=True)
            delta = 100 * (l.firefly - r.fixed)
            pairs.append(
                pd.DataFrame(
                    {
                        "mode": key,
                        "label": label,
                        "first": l.plateifu,
                        "second": r.plateifu,
                        "dm": l.logM - r.logM,
                        "dz": l.z - r.z,
                        "delta": delta,
                    }
                )
            )
            deltas.append(delta.values)
        u, v = deltas
        rng = np.random.default_rng(2405)
        draw = rng.choice(u, (4000, len(u))).mean(1) - rng.choice(
            v, (4000, len(v))
        ).mean(1)
        lo, hi = np.quantile(draw, [0.025, 0.975])
        rows.append(
            {
                "mode": key,
                "pos": len(u),
                "neg": len(v),
                "pos_shift": u.mean(),
                "neg_shift": v.mean(),
                "gap": u.mean() - v.mean(),
                "lo": lo,
                "hi": hi,
            }
        )
    pd.concat(pairs).to_csv(DEST / "pairs.csv", index=False)
    res = pd.DataFrame(rows)
    print(res)
    res.to_csv(DEST / "matched.csv", index=False)


if __name__ == "__main__":
    run()
