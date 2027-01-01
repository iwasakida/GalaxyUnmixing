"""Simultaneous uncertainty for the MAE gain surface and split sensitivity."""

import numpy as np
from frontier_fit import DATA, ERROR, FWHM, OUT, bootstrap, predict, read, save, scores
from sklearn.model_selection import GroupKFold


def band(gain, w):
    flat = gain.reshape(-1, gain.shape[-1]).T
    mean = flat.mean(0)
    boot = w @ flat
    sd = boot.std(0)
    critical = np.quantile(np.max(abs(boot - mean) / sd, axis=1), 0.95)
    return np.stack([mean, mean - critical * sd, mean + critical * sd], 1).reshape(
        *gain.shape[:-1], 3
    )


def main():
    rows = read(OUT / "index.csv")
    hosts = np.array([r["sid"] for r in rows[::4]])
    elapsed = np.array([float(r["elapsed"]) for r in rows]).reshape(-1, 4)
    oof = np.load(DATA / "oof.npz")["predictions"]
    gain = np.array(
        [
            [scores(m, elapsed)["mae"] - scores(s, elapsed)["mae"] for m, s in row]
            for row in oof
        ]
    )
    w = bootstrap(hosts, np.random.default_rng(468))
    intervals = band(gain, w)
    x = np.load(DATA / "grid.npz")["features"]
    z, m, r = np.log(
        [
            [1 + float(a["redshift"]), float(a["stellar_in_half"]), float(a["radius"])]
            for a in rows
        ]
    ).T
    base = np.repeat(np.stack([z, z * z, z**3, m, r, m - 2 * r], 1), 3, axis=0)
    y = np.tile(np.repeat(np.arange(4), 3), len(hosts))
    values = []
    for seed in range(5):
        fold = np.full(len(hosts), -1)
        for k, (tr, te) in enumerate(
            GroupKFold(5, shuffle=True, random_state=4680 + seed).split(
                hosts, groups=hosts
            )
        ):
            assert set(hosts[tr]).isdisjoint(hosts[te])
            fold[te] = k
        group = np.repeat(fold, 12)
        tmp = []
        for i, j in np.ndindex(5, 5):
            f = x[:, :, :, i, j].reshape(-1, 5, 7)
            tmp.append(
                [
                    scores(predict(np.c_[base, a], y, group), elapsed)["mae"].mean()
                    for a in [f[:, :, 0], f.reshape(len(y), -1)]
                ]
            )
        values.append(tmp)
    repeat = np.array(values).reshape(5, 5, 5, 2)
    delta = repeat[..., 0] - repeat[..., 1]
    out = []
    for i, j in np.ndindex(5, 5):
        g, lo, hi = intervals[i, j]
        out.append(
            {
                "fwhm": FWHM[i],
                "error": ERROR[j],
                "gain": g,
                "sim_lo": lo,
                "sim_hi": hi,
                "min_repeat": delta[:, i, j].min(),
                "max_repeat": delta[:, i, j].max(),
            }
        )
    save(OUT / "boundary.csv", out)
    np.save(DATA / "repeats.npy", repeat)


if __name__ == "__main__":
    main()
