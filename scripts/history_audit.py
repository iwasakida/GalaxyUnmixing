"""Exploratory matched concordance and split sensitivity."""

import numpy as np
import pandas as pd
from activity_match import assign, weights
from history_detect import design, interval, model
from history_fetch import OUT
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def pairs(h, y, cols):
    p = np.flatnonzero(y)
    n = np.flatnonzero(~y)
    d = np.stack([(h[k].values[p, None] - h[k].values[n]) / s for k, s in cols.items()])
    i, j = assign(np.where((abs(d) <= 1).all(0), (d**2).sum(0), 1e6))
    return p[i], n[j]


def run():
    x = pd.read_csv(OUT / "mock.csv")
    h = x.groupby("sid", sort=False).mean(numeric_only=True)
    y = h.mu2.values >= 0.25
    oof = pd.read_csv(OUT / "oof.csv")
    rows = []
    ids = []
    for key in ["fit", "alt"]:
        for activity in [False, True]:
            cols = {
                "logM": 0.10,
                "density_contrast": 0.10,
                key + "0": 0.05,
                key + "1": 0.05,
                key + "grad": 0.05,
            }
            if activity:
                cols.update(level=0.3, radial=0.15)
            i, j = pairs(h, y, cols)
            w = weights(len(i), np.random.default_rng(1903)) / len(i)
            for a, b in zip(i, j):
                ids.append(
                    {
                        "proxy": key,
                        "activity": activity,
                        "positive": h.index[a],
                        "negative": h.index[b],
                    }
                )
            for kind in ["LR", "XGB"]:
                for mode in ["augmented", "mean", "spatial", "residual", "adjust"]:
                    q = oof.query("model==@kind and mode==@mode")
                    assert np.array_equal(q.sid, x.sid)
                    p = q.pred.values.reshape(-1, 3)
                    d = p[i, :, None] - p[j, None, :]
                    val = w @ ((d > 0) + 0.5 * (d == 0)).mean((1, 2))
                    if mode == "augmented":
                        base = val
                    if mode == "residual":
                        base = val
                    rows.append(
                        dict(
                            proxy=key,
                            activity=activity,
                            n=len(i),
                            model=kind,
                            mode=mode,
                            **interval(val),
                            **{
                                "delta_" + k: v for k, v in interval(val - base).items()
                            },
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "conditional.csv", index=False)
    pd.DataFrame(ids).to_csv(OUT / "pair_ids.csv", index=False)
    rows = []
    for seed in range(1904, 1914):
        for mode in ["augmented", "mean", "spatial", "residual", "adjust"]:
            pred = {k: np.zeros(len(x)) for k in ["LR", "XGB"]}
            for _, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(
                h, y
            ):
                tr = np.repeat(~np.isin(np.arange(len(y)), test), 3)
                a, b = design(x[tr], x[~tr], mode)
                for kind, values in pred.items():
                    values[~tr] = (
                        model(kind)
                        .fit(a, np.repeat(y, 3)[tr].astype(int))
                        .predict_proba(b)[:, 1]
                    )
            for kind, p in pred.items():
                rows.append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "model": kind,
                        "auc": roc_auc_score(np.repeat(y, 3), p),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "splits.csv", index=False)


if __name__ == "__main__":
    run()
