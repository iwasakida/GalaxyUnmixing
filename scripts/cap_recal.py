"""Nested cross-fitted central PIT recalibration, isolated by galaxy fold."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from cap_eval import cdf, quantile
from cap_maps import DATA, ERROR, FRONT, FWHM, GRID, OUT, read
from cap_train import init, inputs, neural
from frontier_fit import bootstrap, report, save


def inner(cell):
    base, fold, y, mu = inputs()
    i, j = cell
    x = np.c_[
        base, np.load(GRID / "grid.npz")["features"].reshape(len(y), 5, 5, 35)[:, i, j]
    ]
    pit = np.full((5, len(y)), np.nan)
    for a, b in combinations(range(5), 2):
        held = (fold == a) | (fold == b)
        p = neural(x, ~held, 4810 + 5 * a + b)
        u = cdf(p, mu[held])
        for k in [a, b]:
            use = fold[held] != k
            pit[k, np.flatnonzero(held)[use]] = u[use]
    assert np.array_equal(np.isnan(pit), np.arange(5)[:, None] == fold)
    return pit


def thresholds(pit, fold, level):
    edge = np.zeros(len(fold))
    for k in range(5):
        cal = fold != k
        edge[~cal] = np.quantile(abs(pit[k, cal] - 0.5), level)
    return edge


def main():
    _, fold, _, mu = inputs()
    h = np.array([r["sid"] for r in read(FRONT / "split.csv")])
    w = bootstrap(h, np.random.default_rng(469))
    params = np.load(DATA / "flow.npz")["pred"][:, :, 0].astype(float)
    with ProcessPoolExecutor(5, initializer=init, initargs=("flow",)) as pool:
        vals = list(pool.map(inner, np.ndindex(5, 5)))
    pits = np.array(vals).reshape(5, 5, 5, -1)
    results = []
    intervals = []
    for i, j in np.ndindex(5, 5):
        p = params[i, j]
        for level in [0.68, 0.90]:
            edge = thresholds(pits[i, j], fold, level)
            lo = quantile(p, 0.5 - edge)
            hi = quantile(p, 0.5 + edge)
            intervals.append([lo, hi])
            for name, x in [
                ("coverage", (lo <= mu) & (mu <= hi)),
                ("width", hi - lo),
                (
                    "interval_score",
                    hi
                    - lo
                    + 2
                    / (1 - level)
                    * (np.maximum(lo - mu, 0) + np.maximum(mu - hi, 0)),
                ),
            ]:
                v, l, u = report(w, x.reshape(-1, 12).mean(1))
                results.append(
                    {
                        "fwhm": FWHM[i],
                        "error": ERROR[j],
                        "level": level,
                        "metric": name,
                        "value": v,
                        "lo": l,
                        "hi": u,
                    }
                )
    save(OUT / "nested.csv", results)
    np.savez_compressed(
        DATA / "nested.npz",
        pit=pits.astype("f4"),
        limits=np.array(intervals, dtype="f4").reshape(5, 5, 2, 2, -1),
    )


if __name__ == "__main__":
    main()
