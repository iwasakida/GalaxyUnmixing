"""Matched radial comparisons and galaxy bootstrap uncertainty."""

from collections import Counter

import numpy as np
from dyn_models import FIELDS, MODELS, OUT, read, save


def radial():
    data = read(OUT / "radial.csv")
    results = []
    contrast = []
    rng = np.random.default_rng(460)
    for cut in [20, 50]:
        by = {}
        for r in data:
            if int(r["cut"]) != cut:
                continue
            by.setdefault(float(r["target"]), {}).setdefault(r["donor"], []).append(r)
        valid = {
            t: {
                k
                for k, rs in events.items()
                if len(rs) == 4 and min(int(r["views"]) for r in rs) >= 2
            }
            for t, events in by.items()
        }
        for window in [0, 4, 8]:
            grid = sorted(t for t in by if window == 0 or t <= window)
            common = set.intersection(*(valid[t] for t in grid))
            for group in [-1, 0, 1, 2]:
                for t in grid:
                    keys = sorted(
                        k
                        for k in (common if window else valid[t])
                        if group == -1 or int(by[t][k][0]["group"]) == group
                    )
                    if not keys:
                        continue
                    ids, ix = np.unique(
                        [by[t][k][0]["sid"] for k in keys], return_inverse=True
                    )

                    def values(time, by=by, keys=keys):
                        return np.array(
                            [
                                [
                                    [float(row[name]) for name in FIELDS]
                                    for row in by[time][k]
                                ]
                                for k in keys
                            ]
                        )

                    a = values(t)
                    assert np.isfinite(a).all()
                    w = rng.multinomial(
                        len(ids), np.full(len(ids), 1 / len(ids)), size=2000
                    )[:, ix].astype(float)
                    w /= w.sum(1, keepdims=True)
                    avg = a.mean(0)
                    boot = (w @ a.reshape(len(keys), -1)).reshape(-1, 4, 5)
                    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
                    m0 = values(0).mean(0) if window else None
                    info = {
                        "window": window,
                        "cut": cut,
                        "group": group,
                        "target": t,
                        "n": len(keys),
                        "hosts": len(ids),
                    }
                    for j, name in enumerate(FIELDS):
                        delta = boot[:, 3, j] - boot[:, 0, j]
                        ci = np.quantile(delta, [0.025, 0.975])
                        contrast.append(
                            {
                                **info,
                                "field": name,
                                "outer_minus_inner": avg[3, j] - avg[0, j],
                                "lo": ci[0],
                                "hi": ci[1],
                            }
                        )
                        for zone in range(4):
                            results.append(
                                {
                                    **info,
                                    "field": name,
                                    "zone": zone,
                                    "mean": avg[zone, j],
                                    "lo": lo[zone, j],
                                    "hi": hi[zone, j],
                                    "retained": avg[zone, j] / m0[zone, j]
                                    if window and m0[zone, j] > 0
                                    else "",
                                }
                            )
    save(OUT / "zones.csv", results)
    save(OUT / "zone_difference.csv", contrast)


def scales():
    data = read(OUT / "epochs.csv")
    events = {}
    for r in data:
        if float(r["target"]) <= 4:
            events.setdefault(r["donor"], []).append(r)
    table = []
    rng = np.random.default_rng(46)
    for group in range(3):
        subset = [rows for rows in events.values() if int(rows[0]["group"]) == group]
        ids, ix = np.unique([r[0]["sid"] for r in subset], return_inverse=True)
        w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=1500)[
            :, ix
        ].astype(float)
        w = np.vstack([np.ones(len(ix)), w])
        w /= w.sum(1, keepdims=True)
        y = np.array(
            [
                [[float(r["split_" + name]) for name in FIELDS] for r in rows]
                for rows in subset
            ]
        )
        curves = (w @ y.reshape(len(ix), -1)).reshape(len(w), 9, 5)
        for clock in ["elapsed", "dyn", "integral"]:
            time = np.array([[float(r[clock]) for r in rows] for rows in subset])
            tau = np.geomspace(0.01, 40, 85) * (1 if clock == "elapsed" else 70)
            e = np.exp(-time[:, :, None] / tau)
            estimates = []
            for start in range(0, len(w), 100):
                weight = w[start : start + 100]
                x = (weight @ e.reshape(len(ix), -1)).reshape(len(weight), 9, -1)
                z = curves[start : start + 100]
                xx = np.einsum("ijk,ijk->ik", x, x)[:, :, None]
                dot = np.einsum("ijk,ijl->ikl", x, z)
                xm = x.mean(1)[:, :, None]
                zm = z.mean(1)[:, None, :]
                amp = np.maximum(0, (dot - 9 * xm * zm) / (xx - 9 * xm**2))
                floor = zm - amp * xm
                amp = np.where(floor < 0, np.maximum(0, dot / xx), amp)
                floor = floor.clip(0)
                err = (
                    amp * amp * xx
                    + 9 * floor**2
                    + 18 * amp * floor * xm
                    - 2 * dot * amp
                    - 18 * zm * floor
                )
                best = err.argmin(1)
                a = np.take_along_axis(amp, best[:, None, :], axis=1)[:, 0]
                estimates.extend(np.where(a < 1e-10, tau[-1], tau[best]))
            est = np.array(estimates)
            for j, name in enumerate(FIELDS):
                ci = np.quantile(est[1:, j], [0.025, 0.975])
                drop = curves[1:, 0, j] - curves[1:, -1, j]
                first = np.median(time[:, 1])
                last = np.median(time[:, -1])
                table.append(
                    {
                        "clock": clock,
                        "group": group,
                        "field": name,
                        "scale": est[0, j],
                        "lo": ci[0],
                        "hi": ci[1],
                        "first": first,
                        "last": last,
                        "resolved": bool(
                            ci[0] > first
                            and ci[1] < last
                            and np.quantile(drop, 0.025) > 0
                        ),
                    }
                )
    save(OUT / "scales.csv", table)


def selections():
    fits = read(OUT / "fits.csv")
    hist = []
    for clock in ["elapsed", "dyn", "integral"]:
        for criterion in ["aicc", "bic"]:
            winners = Counter()
            for g in range(3):
                for k in FIELDS:
                    rows = [
                        r
                        for r in fits
                        if r["clock"] == clock
                        and r["axis"] == "ratio"
                        and int(r["group"]) == g
                        and r["field"] == k
                    ]
                    winners[min(rows, key=lambda r: float(r[criterion]))["model"]] += 1
            hist.append(
                {
                    "clock": clock,
                    "criterion": criterion,
                    **{k: winners[k] for k in MODELS},
                }
            )
    save(OUT / "selection.csv", hist)


if __name__ == "__main__":
    scales()
    selections()
    radial()
