"""Separate changes in the group means and test residual domain separability."""

import numpy as np
import pandas as pd
from adapt_eval import StandardScaler, power
from external_eval import interval
from reversal_data import DATA, OUT
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def means(q, label, rng):
    # shared resampling counts for overlapping label sets
    v = q.fitmean.values * 100
    w = np.vstack(
        [
            np.ones(len(v)),
            rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=3000),
        ]
    )
    rows = {}
    for k in label:
        for level in [0, 1]:
            mask = q[k].values == level
            a = w[:, mask]
            rows[k, level] = (a @ v[mask]) / a.sum(1)
    return rows


def domain(s, d):
    cols = ["age", "Z", "youngmean", "fitmean", "fitgrad"]
    a = s[cols].values
    b = d[cols].values
    data = np.vstack([a, b])
    y = np.arange(len(data)) >= len(a)
    rows = []
    for seed in range(2203, 2208):
        pred = np.zeros((len(data), 2))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(
            data, y
        ):
            src = data[tr[~y[tr]]]
            i = np.r_[tr[y[tr]], te[y[te]]]
            target = data[i]
            # Fit both transformations on training galaxies only.
            source_scaler = StandardScaler().fit(src)
            target_scaler = StandardScaler().fit(data[tr[y[tr]]])

            def root(sc, x, exponent):
                c = np.cov(sc.transform(x), rowvar=False, bias=True)
                return power(0.95 * c + 0.05 * np.eye(len(cols)), exponent)

            aligned = source_scaler.inverse_transform(
                target_scaler.transform(target)
                @ root(target_scaler, data[tr[y[tr]]], -0.5)
                @ root(source_scaler, src, 0.5)
            )
            for j in [0, 1]:
                x = data.copy()
                if j:
                    x[i] = aligned
                est = RandomForestClassifier(
                    n_estimators=100, min_samples_leaf=7, random_state=seed, n_jobs=1
                )
                pred[te, j] = est.fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        for j in [0, 1]:
            rows.append(
                {"seed": seed, "aligned": j, "auc": roc_auc_score(y, pred[:, j])}
            )
    return rows


def run():
    s = pd.read_csv(DATA / "sim.csv")
    d = pd.read_csv(DATA / "main.csv")
    rng = np.random.default_rng(2208)
    a = means(s, ["major_post"], rng)
    b = means(d, ["major_post", "major_all", "any_all", "tidal"], rng)
    rows = []
    for sample, base, other, key in [("TNG_to_MaNGA", a, b, "major_post")] + [
        (k, b, b, k) for k in ["major_all", "any_all", "tidal"]
    ]:
        pos = other[key, 1] - base["major_post", 1]
        neg = other[key, 0] - base["major_post", 0]
        for name, v in [("positive", pos), ("negative", neg), ("gap", pos - neg)]:
            rows.append({"sample": sample, "component": name, **interval(v)})
    pd.DataFrame(rows).to_csv(OUT / "decomposition.csv", index=False)
    q = d.dropna(subset=["major_post"])
    pd.DataFrame(domain(s, q)).to_csv(OUT / "domain.csv", index=False)


if __name__ == "__main__":
    run()
