"""Matched views and cluster bootstrap within the Step 6 four-zone cohort."""

import h5py
import numpy as np
from memory_bits import FIELDS
from obs_measure import BASE, CASES, DATA, OUT, REPS, ROOT, TIMES, read, save


def matched():
    idx = read(OUT / "index.csv")
    rows = [int(r["row"]) for r in idx]
    epochs = read(BASE / "epochs.csv")
    for i, r in zip(rows, idx):
        assert all(epochs[i][k] == r[k] for k in ("sid", "donor", "target"))
    with h5py.File(ROOT / "data/dynamics/annuli.h5") as f:
        n = f["counts"][:]
        raw = f["information"][rows]
    keep = {r["donor"] for r in idx}
    for i, r in enumerate(epochs):
        if float(r["target"]) <= 4 and ((n[i].min(-1) >= 20).sum(0) < 2).any():
            keep.discard(r["donor"])
    assert len(keep) == 113
    ideal = (raw[..., 0] - raw[..., 1:].mean(-1)).reshape(-1, 4, 1, 3, 4, 1, 5)
    d = np.load(DATA / "scores.npz")
    obs = np.subtract(*np.moveaxis(d["scores"], -1, 0)).reshape(
        -1, 4, REPS, 3, 4, len(CASES), 5
    )
    assert np.array_equal(
        np.isfinite(obs[..., 0, 0]), d["counts"].min(-1).reshape(obs.shape[:5]) >= 20
    )
    x = np.concatenate([np.repeat(ideal, REPS, 2), obs], axis=-2) * 1000.0
    return idx[::4], keep, x


def bootstrap(sid, rng):
    hosts, inverse = np.unique(sid, return_inverse=True)
    w = rng.multinomial(len(hosts), np.full(len(hosts), 1 / len(hosts)), size=3000)[
        :, inverse
    ]
    return w / w.sum(1, keepdims=True)


def main():
    idx, keep, x = matched()
    rng = np.random.default_rng(467)
    output = []
    paired = []
    for zone in range(4):
        z = x[:, :, :, :, zone]
        valid = np.isfinite(z).all(axis=(-1, -2))
        use = np.array([r["donor"] in keep for r in idx]) & (valid.sum(3) >= 2).all(
            (1, 2)
        )
        a = np.nanmean(z[use], axis=3).mean(2)
        records = [r for r, k in zip(idx, use) if k]
        print(zone, len(records))
        if not records:
            continue
        assert np.isfinite(a).all()
        for i, r in enumerate(records):
            for t, time in enumerate(TIMES):
                for j, case in enumerate(["ideal", *CASES]):
                    paired.append(
                        {
                            "sid": r["sid"],
                            "donor": r["donor"],
                            "zone": zone,
                            "time": time,
                            "case": case,
                            **dict(zip(FIELDS, a[i, t, j])),
                        }
                    )
        for group in [-1, 0, 1, 2]:
            sub = np.array([group == -1 or int(r["group"]) == group for r in records])
            sid = np.array([r["sid"] for r in records])[sub]
            if len(set(sid)) < 5:
                continue
            b = a[sub].astype(float)
            w = bootstrap(sid, rng)
            means = np.vstack(
                [
                    b.mean(0, keepdims=True),
                    (w @ b.reshape(len(b), -1)).reshape(len(w), *b.shape[1:]),
                ]
            )
            ideal, psf, bins, mock, double, noise, rotate = np.moveaxis(means, 2, 0)
            stats = {
                "ideal": ideal,
                "psf": psf,
                "bin": bins,
                "mock": mock,
                "double": double,
                "noise": noise,
                "rotate": rotate,
                "mock_minus_rotate": mock - rotate,
                "double_minus_noise": double - noise,
                "mock_minus_noise": mock - noise,
                "mock_minus_ideal": mock - ideal,
                "mock_minus_bin": mock - bins,
                "mock_change": mock - mock[:, [0]],
                "retained_pct": 100 * mock / ideal,
            }
            for metric, val in stats.items():
                lo, hi = np.percentile(val[1:], [2.5, 97.5], axis=0)
                for t, time in enumerate(TIMES):
                    for k, name in enumerate(FIELDS):
                        output.append(
                            {
                                "zone": zone,
                                "group": group,
                                "events": len(sid),
                                "hosts": len(set(sid)),
                                "time": time,
                                "field": name,
                                "metric": metric,
                                "value": val[0, t, k],
                                "lo": lo[t, k],
                                "hi": hi[t, k],
                            }
                        )
    save(OUT / "summary.csv", output)
    save(OUT / "events.csv", paired)


if __name__ == "__main__":
    main()
