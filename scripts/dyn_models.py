"""Nonnegative grid fits on time-bin means, scored on unseen galaxies."""

from itertools import combinations

import numpy as np
from dyn_radial import DATA, FIELDS, OUT, read, save
from sklearn.model_selection import GroupKFold

CLOCKS = ["elapsed", "dyn", "integral"]
MODELS = ["exp", "floor", "double", "power"]
COUNTS = [2, 3, 5, 4]


def dictionary(x, kind):
    # x in Gyr or dimensionless crossing times
    scale = 1 if kind == "elapsed" else 70
    tau = np.geomspace(0.01, 40, 85) * scale
    exp = np.exp(-x[:, :, None] / tau)
    t0, alpha = np.meshgrid(
        np.geomspace(0.01, 40, 34) * scale, np.geomspace(0.05, 10, 26)
    )
    params = np.c_[t0.ravel(), alpha.ravel()]
    power = (1 + x[:, :, None] / params[:, 0]) ** (-params[:, 1])
    return exp, tau, power, params


def solve(y, basis):
    """Batched nonnegative least squares for up to three columns."""
    n, _t, k = basis.shape
    result = np.zeros((n, k, y.shape[1]))
    loss = np.full((n, y.shape[1]), np.inf)
    for m in range(1, k + 1):
        for cols in combinations(range(k), m):
            x = basis[:, :, cols]
            beta = np.linalg.pinv(x, rcond=1e-10) @ y
            beta = beta.clip(0)
            errors = ((x @ beta - y) ** 2).sum(1)
            better = errors < loss
            loss = np.minimum(loss, errors)
            full = np.zeros_like(result)
            full[:, cols, :] = beta
            result = np.where(better[:, None, :], full, result)
    ix = loss.argmin(0)
    return ix, result[ix, :, np.arange(y.shape[1])], loss.min(0)


def fit(x, y, train, test, clock, models):
    if "power" in models:
        xp, tau, pw, params = dictionary(x, clock)
    else:
        tau = np.geomspace(0.01, 40, 85) * (1 if clock == "elapsed" else 70)
        xp = np.exp(-x[:, :, None] / tau)
    for kind in models:
        all_x = pw if kind == "power" else xp
        a = all_x[train, : y.shape[1]].mean(0).T
        ix = np.arange(len(a))[:, None]
        if kind == "double":
            i, j = np.triu_indices(len(a), k=1)
            ix = np.c_[i, j]
        basis = a[ix].transpose(0, 2, 1)
        if kind != "exp":
            basis = np.concatenate([basis, np.ones_like(basis[:, :, :1])], axis=2)
        best, coef, rss = solve(y[train].mean(0), basis)
        for f, field in enumerate(FIELDS):
            ids = ix[best[f]]
            b = coef[f]
            pred = all_x[test][:, :, ids] @ b[: len(ids)]
            floor = 0 if kind == "exp" else b[-1]
            pred += floor
            est = params[ids[0]] if kind == "power" else tau[ids]
            k = COUNTS[MODELS.index(kind)] + 1
            n = y.shape[1]
            ll = n * np.log(max(rss[f] / n, 1e-30))
            rec = {
                "field": field,
                "model": kind,
                "scale": est[0],
                "scale2_or_alpha": est[1] if len(est) > 1 else "",
                "A": b[0],
                "A2": b[1] if kind == "double" else "",
                "floor": floor,
                "aicc": ll + 2 * k + 2 * k * (k + 1) / (n - k - 1),
                "bic": ll + k * np.log(n),
            }
            yield f, rec, pred


def input_data():
    groups = {}
    for r in read(OUT / "epochs.csv"):
        groups.setdefault(r["donor"], []).append(r)
    seq = list(groups.values())
    target = np.array([0, 0.15, 0.3, 0.6, 1, 1.5, 2, 3, 4, 6, 8])
    values = np.full((len(seq), len(target), len(FIELDS)), np.nan)
    clocks = {name: np.full(values.shape[:2], np.nan) for name in CLOCKS}
    for i, event in enumerate(seq):
        for j, r in enumerate(event):
            assert float(r["target"]) == target[j]
            values[i, j] = [float(r["split_" + k]) for k in FIELDS]
            for name in CLOCKS:
                clocks[name][i, j] = float(r[name])
    return [e[0] for e in seq], values, clocks


def run():
    info, y, clocks = input_data()

    def col(k):
        return np.array([float(r[k]) for r in info])

    sid = col("sid")
    axes = {"ratio": col("group").astype(int), "common": np.zeros(len(info), int)}
    for name, key in [("mass", "Mstar0"), ("z", "z0_merge")]:
        axes[name] = (col(key) >= np.median(col(key))).astype(int)
    folds = np.empty(len(sid), int)
    for fold, (_, te) in enumerate(
        GroupKFold(5, shuffle=True, random_state=46).split(sid, groups=sid)
    ):
        folds[te] = fold
    save(
        OUT / "folds.csv",
        [
            {
                **{
                    k: r[k]
                    for k in ("sid", "donor", "mu", "Mstar0", "z0_merge", "tdyn0")
                },
                "fold": folds[i],
            }
            for i, r in enumerate(info)
        ],
    )
    params = []
    predictions = {}
    for clock in CLOCKS:
        for axis, labels in axes.items():
            kinds = MODELS if axis == "ratio" else ["floor"]
            for group in np.unique(labels):
                members = labels == group
                for fold in [-1, *range(5)]:
                    if axis in ("mass", "z"):
                        covariate = col("Mstar0" if axis == "mass" else "z0_merge")
                        members = (
                            covariate >= np.median(covariate[folds != fold])
                        ) == group
                    train = members & (folds != fold)
                    test = members if fold == -1 else members & (folds == fold)
                    for f, rec, pred in fit(
                        clocks[clock], y[:, :9], train, test, clock, kinds
                    ):
                        if fold == -1:
                            params.append(
                                {
                                    "clock": clock,
                                    "axis": axis,
                                    "group": group,
                                    "n": int(train.sum()),
                                    "first": np.median(clocks[clock][train, 1]),
                                    "last": np.median(clocks[clock][train, 8]),
                                    **rec,
                                }
                            )
                        else:
                            key = (clock, axis, rec["model"])
                            if key not in predictions:
                                predictions[key] = np.full_like(y, np.nan)
                            predictions[key][test, :, f] = pred
            print(clock, axis, flush=True)
    assert all(
        np.array_equal(np.isfinite(y), np.isfinite(p)) for p in predictions.values()
    )
    save(OUT / "fits.csv", params)
    np.savez_compressed(
        DATA / "predictions.npz",
        **{"_".join(k): v for k, v in predictions.items()},
        observed=y,
        folds=folds,
    )
    scores = []
    gains = []
    ids, ix = np.unique(sid, return_inverse=True)
    w = (
        np.random.default_rng(46)
        .multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=3000)[:, ix]
        .astype(float)
    )
    w = np.vstack([np.ones(len(sid)), w])
    for horizon, sl in [("post", slice(1, 9)), ("future", slice(9, 11))]:
        for scope in [-1, 0, 1, 2]:
            keep = (axes["ratio"] == scope) | (scope == -1)
            if horizon == "future":
                keep &= np.isfinite(y[:, 10, 0])
            ww = w[:, keep]
            ww = ww / ww.sum(1)[:, None]
            metrics = {}
            for key, p in predictions.items():
                loss = ((p[keep, sl] - y[keep, sl]) ** 2).mean(1)
                metrics[key] = np.sqrt(ww @ np.c_[loss, loss.mean(1)])
                for f, field in enumerate(FIELDS + ["pooled"]):
                    vals = metrics[key][:, f]
                    lo, hi = np.quantile(vals[1:], [0.025, 0.975])
                    scores.append(
                        {
                            "period": horizon,
                            "ratio": scope,
                            "events": int(keep.sum()),
                            "field": field,
                            "clock": key[0],
                            "axis": key[1],
                            "model": key[2],
                            "rmse": vals[0],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
            for key, m in metrics.items():
                refs = []
                if key[0] != "elapsed":
                    refs.append(("clock", ("elapsed", *key[1:])))
                if key[1] == "ratio" and key[2] != "floor":
                    refs.append(("shape", (key[0], key[1], "floor")))
                if key[1] != "common" and key[2] == "floor":
                    refs.append(("grouping", (key[0], "common", "floor")))
                for contrast, ref in refs:
                    for f, field in enumerate(FIELDS + ["pooled"]):
                        d = metrics[ref][:, f] - m[:, f]
                        lo, hi = np.quantile(d[1:], [0.025, 0.975])
                        gains.append(
                            {
                                "period": horizon,
                                "ratio": scope,
                                "field": field,
                                "clock": key[0],
                                "axis": key[1],
                                "model": key[2],
                                "contrast": contrast,
                                "reference": "_".join(ref),
                                "gain": d[0],
                                "lo": lo,
                                "hi": hi,
                            }
                        )
    save(OUT / "scores.csv", scores)
    save(OUT / "gains.csv", gains)


if __name__ == "__main__":
    run()
