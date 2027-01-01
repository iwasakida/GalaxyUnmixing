"""Single-view time inference, fixed regularization, galaxy-held-out predictions."""

import numpy as np
from frontier_grid import DATA, ERROR, FWHM, OUT, TIMES, read, save
from memory_bits import FIELDS
from obs_summary import bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def folds(host):
    fold = np.full(len(host), -1)
    for i, (tr, te) in enumerate(GroupKFold(5).split(host, groups=host)):
        assert not set(host[tr]) & set(host[te])
        fold[te] = i
    assert min(fold) >= 0
    return fold


def predict(x, y, fold):
    p = np.zeros((len(y), 4))
    for k in range(5):
        tr = fold != k
        scale = StandardScaler().fit(x[tr])
        a = scale.transform(x).clip(-5, 5)
        model = LogisticRegression(alpha=50, max_iter=500, tol=1e-6).fit(a[tr], y[tr])
        p[~tr] = model.predict_proba(a[~tr])
    assert np.allclose(p.sum(1), 1)
    return p.reshape(-1, 4, 3, 4)


def scores(p, elapsed):
    t = np.array(TIMES)
    ix = (np.cumsum(p, axis=-1) < 0.5).sum(-1)
    output = {
        "mae": abs(t[ix] - elapsed[..., None]).mean((1, 2)),
        "accuracy": (p.argmax(-1) == np.arange(4)[:, None]).mean((1, 2)),
        "bits": -np.log2(p.diagonal(axis1=1, axis2=3)).mean((1, 2)),
    }
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        pair = p[:, [i, j]][:, :, :, [i, j]]
        output[f"acc_{TIMES[i]}_{TIMES[j]}"] = (
            pair.argmax(-1) == np.arange(2)[:, None]
        ).mean((1, 2))
    return output


def report(w, values):
    return [float(values.mean()), *np.percentile(w @ values, [2.5, 97.5])]


def main():
    rows = read(OUT / "index.csv")
    d = np.load(DATA / "grid.npz")
    hosts = np.array([r["sid"] for r in rows[::4]])
    fold = folds(hosts)
    group = np.repeat(fold, 12)
    y = np.tile(np.repeat(np.arange(4), 3), len(hosts))
    elapsed = np.array([float(r["elapsed"]) for r in rows]).reshape(-1, 4)
    z, m, r = np.log(
        [
            [1 + float(a["redshift"]), float(a["stellar_in_half"]), float(a["radius"])]
            for a in rows
        ]
    ).T
    base = np.repeat(np.stack([z, z * z, z**3, m, r, m - 2 * r], 1), 3, axis=0)
    common = predict(base, y, group)
    control = scores(common, elapsed)
    rng = np.random.default_rng(468)
    w = bootstrap(hosts, rng)
    out = []
    preds = []
    x = d["features"]
    for i, f in enumerate(FWHM):
        for j, e in enumerate(ERROR):
            features = x[:, :, :, i, j].reshape(-1, 5, 7)
            mean = predict(np.c_[base, features[:, :, 0]], y, group)
            full = predict(np.c_[base, features.reshape(len(y), -1)], y, group)
            preds.append([mean, full])
            a, b = scores(mean, elapsed), scores(full, elapsed)
            for metric, values in b.items():
                for model, vec in [
                    ("control", control[metric]),
                    ("means", a[metric]),
                    ("spatial", values),
                    ("gain_control", values - control[metric]),
                    ("gain_means", values - a[metric]),
                ]:
                    if metric in ("bits", "mae") and model.startswith("gain"):
                        vec = -vec
                    val, lo, hi = report(w, vec)
                    out.append(
                        {
                            "fwhm": f,
                            "error": e,
                            "metric": metric,
                            "model": model,
                            "value": val,
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    preds = np.array(preds).reshape(5, 5, 2, len(hosts), 4, 3, 4)
    np.savez_compressed(DATA / "oof.npz", predictions=preds, control=common, fold=fold)
    save(OUT / "recovery.csv", out)
    diff = []
    for i, j in np.ndindex(5, 5):
        for ref, ii, jj in [("reference", 1, 3), ("sharp", 0, j), ("noerror", i, 0)]:
            a = scores(preds[i, j, 1], elapsed)
            b = scores(preds[ii, jj, 1], elapsed)
            for metric in a:
                vec = (a[metric] - b[metric]) * (-1 if metric in ["bits", "mae"] else 1)
                val, lo, hi = report(w, vec)
                diff.append(
                    {
                        "fwhm": FWHM[i],
                        "error": ERROR[j],
                        "relative_to": ref,
                        "metric": metric,
                        "gain": val,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    save(OUT / "contrasts.csv", diff)
    previous = {
        r["donor"]
        for r in read(OUT.parent / "observing/events.csv")
        if r["zone"] == "0"
    }
    raw = d["score"]
    valid = (d["counts"].min(-1) >= 20).all(-1)
    eligible = np.array([r["donor"] in previous for r in rows[::4]]) & (
        valid.sum(2) >= 2
    ).all(1)
    assert np.array_equal(np.isfinite(raw[..., 0, 0, 0]), d["counts"].min(-1) >= 20)
    info = (raw[..., 0] - raw[..., 1]) * 1000
    a = np.nanmean(
        np.where(valid[..., None, None, None], info, np.nan)[eligible], axis=2
    )
    assert np.isfinite(a).all()
    w = bootstrap(hosts[eligible], rng)
    print("matched", eligible.sum(), len(set(hosts[eligible])))
    records = []
    for t, i, j, k in np.ndindex(4, 5, 5, 5):
        v = a[:, t, i, j, k]
        for label, vec in [
            ("info", v),
            ("minus_reference", v - a[:, t, 1, 3, k]),
            ("minus_sharp", v - a[:, t, 0, j, k]),
            ("minus_noerror", v - a[:, t, i, 0, k]),
        ]:
            val, lo, hi = report(w, vec)
            records.append(
                {
                    "time": TIMES[t],
                    "fwhm": FWHM[i],
                    "error": ERROR[j],
                    "field": FIELDS[k],
                    "metric": label,
                    "value": val,
                    "lo": lo,
                    "hi": hi,
                }
            )
    save(OUT / "origin.csv", records)
    save(
        OUT / "split.csv",
        [
            {
                "sid": r["sid"],
                "donor": r["donor"],
                "fold": fold[i],
                "origin_sample": int(eligible[i]),
            }
            for i, r in enumerate(rows[::4])
        ],
    )


if __name__ == "__main__":
    main()
