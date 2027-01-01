"""Fit a nonnegative plateau and decaying excess, resampling whole galaxies."""

from itertools import combinations

import numpy as np
from memory_bits import FIELDS
from track_fetch import DATA, GRID, OUT, read, save

TAUS = np.geomspace(0.03, 40, 501)
REPS = 2000
GROUPS = ("low", "mid", "high")


def fit(t, y):
    # Profile out A and B for every tau, with boundary solutions for A=0 or B=0.
    x = np.exp(-t[None, :] / TAUS[:, None])
    xc = x - x.mean(1, keepdims=True)
    a = np.maximum(0, y @ xc.T / (xc**2).sum(1))
    b = y.mean(1, keepdims=True) - a * x.mean(1)
    dot = y @ x.T
    xx = (x * x).sum(1)
    a = np.where(b < 0, np.maximum(0, dot / xx), a)
    b = np.maximum(0, b)
    error = (
        (y * y).sum(1, keepdims=True)
        - 2 * a * dot
        - 2 * b * y.sum(1, keepdims=True)
        + a * a * xx
        + 2 * a * b * x.sum(1)
        + b * b * len(t)
    )
    j = np.argmin(error, axis=1)
    k = np.arange(len(j)), j
    tau = TAUS[j].copy()
    tau[a[k] < 1e-10] = np.nan
    return tau, a[k], b[k], np.sqrt(np.maximum(error[k], 0) / len(t))


def half(t, y):
    below = np.flatnonzero(y <= y[0] * 0.5)
    if not len(below) or y[0] <= 0:
        return np.nan
    i = below[0]
    return t[i - 1] + (t[i] - t[i - 1]) * (y[i - 1] - y[0] * 0.5) / (y[i - 1] - y[i])


def bounds(vals):
    return np.quantile(vals, [0.025, 0.975])


def run():
    records = read(OUT / "series.csv")
    curves = []
    estimates = []
    contrasts = []
    draws = {}
    for window in [4, 8]:
        grid = sorted(t for t in GRID if t <= window)
        groups = {}
        for r in records:
            if float(r["lo"]) >= window and float(r["target"]) <= window:
                groups.setdefault(r["donor"], []).append(r)
        seq = list(groups.values())
        assert all([float(r["target"]) for r in group] == grid for group in seq)
        sid = np.array([group[0]["sid"] for group in seq])
        ratio = np.digitize([float(group[0]["mu"]) for group in seq], [0.25, 0.5])
        ids, ix = np.unique(sid, return_inverse=True)
        rng = np.random.default_rng(46 + window)
        mult = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=REPS)[
            :, ix
        ]
        for j, group in enumerate(GROUPS):
            mask = ratio == j
            n = mask.sum()
            sub = [e for e, m in zip(seq, mask) if m]
            ts = np.array([[float(r["elapsed"]) for r in e] for e in sub])
            t = ts.mean(0)
            w = mult[:, mask].astype(float)
            assert np.all(w.sum(1) > 0)
            w /= w.sum(1, keepdims=True)
            for method in ["split", "same", "open"]:
                for field in FIELDS:
                    key = method + "_" + field
                    y = np.array([[float(r[key]) for r in e] for e in sub])
                    means = np.vstack([y.mean(0), w @ y])
                    tau, a, b, rmse = fit(t, means)
                    draws[window, method, field, group] = tau[1:]
                    # Undefined decay (flat fit) cannot give an upper time limit.
                    ci = bounds(np.nan_to_num(tau[1:], nan=TAUS[-1]))
                    decline = means[:, 0] - means[:, -1]
                    dl, dh = bounds(decline[1:])
                    status = "resolved"
                    if dl <= 0 or not np.isfinite(tau[0]):
                        status = "unclear_drop"
                    elif ci[0] <= t[1]:
                        status = "fast_or_unresolved"
                    elif ci[1] >= window:
                        status = "long_or_unresolved"
                    info = {
                        "window": window,
                        "method": method,
                        "field": field,
                        "group": group,
                        "events": n,
                        "hosts": len(set(sid[mask])),
                    }
                    estimates.append(
                        {
                            **info,
                            "tau": tau[0],
                            "low": ci[0],
                            "high": ci[1],
                            "status": status,
                            "excess": a[0],
                            "floor": b[0],
                            "rmse": rmse[0],
                            "half_total": half(t, means[0]),
                            "drop": decline[0],
                            "drop_low": dl,
                            "drop_high": dh,
                            "flat_boot": np.isnan(tau[1:]).mean(),
                        }
                    )
                    low, high = np.quantile(means[1:], [0.025, 0.975], axis=0)
                    for k, target in enumerate(grid):
                        curves.append(
                            {
                                **info,
                                "target": target,
                                "elapsed": t[k],
                                "mean": means[0, k],
                                "low": low[k],
                                "high": high[k],
                                "fitted": b[0] + a[0] * np.exp(-t[k] / tau[0])
                                if np.isfinite(tau[0])
                                else b[0],
                            }
                        )
        for f in FIELDS:
            for g, h in combinations(GROUPS, 2):
                pair = [
                    next(
                        r
                        for r in estimates
                        if (r["window"], r["method"], r["field"], r["group"])
                        == (window, "split", f, key)
                    )
                    for key in [g, h]
                ]
                dif = draws[window, "split", f, h] - draws[window, "split", f, g]
                both = all(r["status"] == "resolved" for r in pair)
                lo, hi = bounds(dif[np.isfinite(dif)]) if both else ("", "")
                contrasts.append(
                    {
                        "window": window,
                        "field": f,
                        "groups": h + "-" + g,
                        "resolved": both,
                        "diff": pair[1]["tau"] - pair[0]["tau"] if both else "",
                        "low": lo,
                        "high": hi,
                    }
                )
    save(OUT / "timescales.csv", estimates)
    save(OUT / "means.csv", curves)
    save(OUT / "contrasts.csv", contrasts)
    np.savez_compressed(
        DATA / "bootstrap.npz", **{"_".join(map(str, k)): v for k, v in draws.items()}
    )


if __name__ == "__main__":
    run()
