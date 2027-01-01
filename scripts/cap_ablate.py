"""Estimate added spatial gain within each tabular model, keeping the same folds."""

from concurrent.futures import ProcessPoolExecutor

import cap_train as train
import numpy as np
from cap_eval import (
    DATA,
    ERROR,
    FRONT,
    FWHM,
    OUT,
    band,
    bootstrap,
    load,
    read,
    save,
    scores,
)


def means(cell):
    i, j = cell
    x = np.c_[train.base, train.features[:, i, j, ::7]]
    result = np.zeros((3, len(x), 4))
    for k in range(5):
        tr = train.fold != k
        result[:2, ~tr] = train.tree(x, tr, train.y, 4690 + k, time_only=True)
        result[2, ~tr] = train.neural(x, tr, 4690 + k)[:, :4]
    return result


def main():
    with ProcessPoolExecutor(4, initializer=train.init, initargs=("flow",)) as pool:
        raw = np.array(list(pool.map(means, np.ndindex(5, 5)))).reshape(
            5, 5, 3, -1, 4, 3, 4
        )
    np.savez_compressed(DATA / "means.npz", time=raw.astype("f4"))
    p, _ = load()
    rows = read(FRONT / "index.csv")
    elapsed = np.array([float(r["elapsed"]) for r in rows]).reshape(-1, 4)
    hosts = np.array([r["sid"] for r in rows[::4]])
    w = bootstrap(hosts, np.random.default_rng(469))
    delta = []
    for i, j, k in np.ndindex(5, 5, 3):
        delta.append(
            scores(raw[i, j, k], elapsed)["mae"]
            - scores(p[i, j, [1, 2, 4][k], ..., :4], elapsed)["mae"]
        )
    b = band(np.array(delta).reshape(5, 5, 3, -1), w)
    save(
        OUT / "spatial.csv",
        [
            {
                "fwhm": FWHM[i],
                "error": ERROR[j],
                "model": ["RF", "XGB", "Flow"][k],
                "gain": b[i, j, k, 0],
                "lo": b[i, j, k, 1],
                "hi": b[i, j, k, 2],
            }
            for i, j, k in np.ndindex(5, 5, 3)
        ],
    )


if __name__ == "__main__":
    main()
