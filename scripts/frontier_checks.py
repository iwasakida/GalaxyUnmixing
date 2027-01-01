"""Same-snapshot and same-fold pairs, and recovery of merger mass ratio."""

import numpy as np
from frontier_fit import (
    DATA,
    ERROR,
    FWHM,
    OUT,
    TIMES,
    LogisticRegression,
    StandardScaler,
    bootstrap,
    read,
    save,
)


def matched(rows, h, oof):
    snap = np.array([r["snap"] for r in rows]).reshape(-1, 4)
    fold = oof["fold"]
    pred = oof["predictions"]
    w = bootstrap(h, np.random.default_rng(476))
    out = []
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        a, b = np.where(
            (snap[:, i, None] == snap[None, :, j])
            & (h[:, None] != h[None, :])
            & (fold[:, None] == fold[None, :])
        )
        weight = w[:, a] * w[:, b]
        weight = weight / weight.sum(1, keepdims=True)

        def concordance(p, i=i, j=j, a=a, b=b):
            odds = p[..., i] / p[..., j]
            diff = odds[a, i, :, None] - odds[b, j, None, :]
            return ((diff > 0) + 0.5 * (diff == 0)).mean((1, 2))

        for u, v in np.ndindex(5, 5):
            m, s = map(concordance, pred[u, v])
            base = concordance(oof["control"])
            for name, x in [
                ("control", base),
                ("mean", m),
                ("spatial", s),
                ("gain_mean", s - m),
                ("gain_control", s - base),
            ]:
                lo, hi = np.percentile(weight @ x, [2.5, 97.5])
                out.append(
                    {
                        "early": TIMES[i],
                        "late": TIMES[j],
                        "pairs": len(a),
                        "hosts": len(set(h[a]) | set(h[b])),
                        "fwhm": FWHM[u],
                        "error": ERROR[v],
                        "model": name,
                        "value": x.mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    save(OUT / "matched.csv", out)


def ratio(rows, h, oof):
    z, m, r = np.log(
        [
            [1 + float(a["redshift"]), float(a["stellar_in_half"]), float(a["radius"])]
            for a in rows
        ]
    ).T
    base = np.repeat(np.stack([z, z * z, z**3, m, r, m - 2 * r], 1), 3, axis=0)
    fold = np.repeat(oof["fold"], 12)
    w = bootstrap(h, np.random.default_rng(477))
    w = np.vstack([np.ones(len(h)), w])
    x = np.load(DATA / "grid.npz")["features"]
    out = []
    store = []
    for cut in [0.25, 0.5]:
        positive = np.array([float(a["mu"]) >= cut for a in rows[::4]])
        y = np.repeat(positive, 12)

        def fit(a, y=y):
            p = np.zeros(len(a))
            for k in range(5):
                tr = fold != k
                data = StandardScaler().fit(a[tr]).transform(a).clip(-5, 5)
                model = LogisticRegression(
                    alpha=50, max_iter=500, class_weight="balanced"
                ).fit(data[tr], y[tr])
                p[~tr] = model.predict_proba(data[~tr])[:, 1]
            return p.reshape(-1, 4, 3)

        def evaluate(p, positive=positive):
            right = ((p >= 0.5) == positive[:, None, None]).mean(2)
            return (
                sum(
                    (w[:, g] @ right[g]) / w[:, g].sum(1, keepdims=True)
                    for g in [positive, ~positive]
                )
                / 2
            )

        common = fit(base)
        for i, j in np.ndindex(5, 5):
            f = x[:, :, :, i, j].reshape(-1, 5, 7)
            p = [
                common,
                fit(np.c_[base, f[:, :, 0]]),
                fit(np.c_[base, f.reshape(len(y), -1)]),
            ]
            store.append(p)
            c, mn, s = map(evaluate, p)
            for name, acc in [
                ("control", c),
                ("means", mn),
                ("spatial", s),
                ("gain_means", s - mn),
                ("gain_control", s - c),
            ]:
                for t, time in enumerate(TIMES):
                    lo, hi = np.percentile(acc[1:, t], [2.5, 97.5])
                    out.append(
                        {
                            "cut": cut,
                            "time": time,
                            "fwhm": FWHM[i],
                            "error": ERROR[j],
                            "model": name,
                            "balanced": acc[0, t],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    save(OUT / "ratio.csv", out)
    np.savez_compressed(
        DATA / "ratio.npz",
        prob=np.array(store, dtype="f4").reshape(2, 5, 5, 3, len(h), 4, 3),
    )


if __name__ == "__main__":
    rows = read(OUT / "index.csv")
    hosts = np.array([r["sid"] for r in rows[::4]])
    oof = np.load(DATA / "oof.npz")
    matched(rows, hosts, oof)
    ratio(rows, hosts, oof)
