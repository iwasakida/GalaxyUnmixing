"""Cross-validated major merger detection and field-level Shapley information gains."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import comb

import numpy as np
from detect_data import DATA, OUT, read, save
from memory_bits import FIELDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def fit(x, y, fold, model):
    p = np.empty(y.size)
    for k in range(5):
        tr = fold != k
        if model == "LR":
            a = StandardScaler().fit(x[tr]).transform(x).clip(-5, 5)
            est = LogisticRegression(alpha=50, max_iter=400)
        else:
            a = x
            est = XGBClassifier(
                n_estimators=55,
                max_depth=2,
                min_child_weight=5,
                learning_rate=0.06,
                subsample=0.9,
                colsample_bytree=0.85,
                n_jobs=1,
                random_state=471 + k,
            )
        p[~tr] = est.fit(a[tr], y[tr]).predict_proba(a[~tr])[:, 1]
    return p.reshape(-1, 3)


def subset(x, b, mask):
    chosen = [i for i in range(5) if mask & (1 << i)]
    return np.c_[b, x[:, chosen].reshape(len(x), -1)] if chosen else b


def loss(y, p):
    return -np.log2(np.where(y[:, None], p, 1 - p).clip(1e-10)).mean(-1)


def auc(y, p, w):
    # Single-view discrimination, with a common resampling weight per galaxy.
    a = p[y].reshape(-1, 1)
    b = p[~y].reshape(1, -1)
    c = ((a > b) + 0.5 * (a == b)).reshape(y.sum(), 3, (~y).sum(), 3).mean((1, 3))
    return ((w[:, y] @ c) * w[:, ~y]).sum(1) / (w[:, y].sum(1) * w[:, ~y].sum(1))


def shapley(u):
    vals = []
    for i in range(5):
        vals.append(
            sum(
                (u[s | 1 << i] - u[s]) / (5 * comb(4, s.bit_count()))
                for s in range(32)
                if not s & (1 << i)
            )
        )
    np.testing.assert_allclose(sum(vals), u[31] - u[0], atol=1e-9)
    sy = []
    for i, j in combinations(range(5), 2):
        a, b = 1 << i, 1 << j
        sy.append(
            sum(
                (u[s | a | b] - u[s | a] - u[s | b] + u[s])
                / (4 * comb(3, s.bit_count()))
                for s in range(32)
                if not s & (a | b)
            )
        )
    return np.array(vals + sy)


def interval(a):
    return {
        "value": a[0],
        "lo": np.quantile(a[1:], 0.025),
        "hi": np.quantile(a[1:], 0.975),
    }


def run(task):
    model, label = task
    rows = read(OUT / "galaxies.csv")
    base = np.repeat(
        np.array([[float(r["logM"]), float(r["logR"])] for r in rows]), 3, 0
    )
    y = np.array([float(r[label]) >= 0.25 for r in rows])
    fof = np.array([r["fof"] for r in rows])
    fold = np.full(len(y), -1)
    for k, (tr, te) in enumerate(
        StratifiedGroupKFold(5, shuffle=True, random_state=471).split(base[::3], y, fof)
    ):
        assert set(fof[tr]).isdisjoint(fof[te])
        fold[te] = k
    assert min(fold) == 0
    x = np.load(DATA / "features.npz")["x"][:, :, 1, 3].reshape(-1, 5, 7)

    def learn(a):
        return fit(a, np.repeat(y, 3), np.repeat(fold, 3), model)

    p = {
        str(s): learn(subset(x, base, s))
        for s in (range(32) if label == "mu2" else [0, 31])
    }
    p["means"] = learn(np.c_[base, x[:, :, 0]])
    p["prior"] = np.repeat(
        np.array([y[fold != k].mean() for k in fold])[:, None], 3, axis=1
    )
    if label == "mu2":
        p["sharp"] = learn(
            np.c_[
                base,
                np.load(DATA / "features.npz")["x"][:, :, 0, 2].reshape(len(base), -1),
            ]
        )
        p["poor"] = learn(
            np.c_[
                base,
                np.load(DATA / "features.npz")["x"][:, :, 4, 4].reshape(len(base), -1),
            ]
        )
    np.savez_compressed(DATA / f"{model}_{label}.npz", y=y, fold=fold, **p)
    w = np.random.default_rng(471).multinomial(
        len(y), np.full(len(y), 1 / len(y)), size=3000
    )
    w = np.vstack([np.ones(len(y)), w])
    stats = []
    fields = []
    meta = {
        "model": model,
        "label": label,
        "positive": int(y.sum()),
        "negative": int((~y).sum()),
    }
    ref = auc(y, p["0"], w)
    mean = auc(y, p["means"], w)
    for name in ["0", "means", "31", "sharp", "poor"]:
        if name not in p:
            continue
        z = p[name]
        a = auc(y, z, w)
        ll = loss(y, z)
        metrics = {
            "auc": a,
            "gain_base": a - ref,
            "gain_means": a - mean,
            "bits": w @ ll / len(y),
            "bits_vs_prior": w @ (loss(y, p["prior"]) - ll) / len(y),
            "brier": w @ ((y[:, None] - z) ** 2).mean(1) / len(y),
        }
        for metric, v in metrics.items():
            stats.append(
                {
                    **meta,
                    "input": name,
                    "metric": metric,
                    "ap": average_precision_score(np.repeat(y, 3), z.ravel()),
                    **interval(v),
                }
            )
    if label == "mu2":
        u = np.array([-loss(y, p[str(s)]) for s in range(32)])
        vals = shapley(u)
        names = FIELDS + [f"{a}+{b}" for a, b in combinations(FIELDS, 2)]
        draws = w @ vals.T / len(y)
        sd = draws[1:].std(0)
        crit = np.quantile(np.max(abs(draws[1:] - draws[0]) / sd, 1), 0.95)
        for i, n in enumerate(names):
            fields.append(
                {
                    **meta,
                    "field": n,
                    **interval(draws[:, i]),
                    "sim_lo": draws[0, i] - crit * sd[i],
                    "sim_hi": draws[0, i] + crit * sd[i],
                }
            )
    return stats, fields


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        res = list(
            pool.map(
                run,
                [
                    (m, label)
                    for m in ["LR", "XGB"]
                    for label in ["mu2", "mu1", "mu4", "past2", "any2", "strict2"]
                ],
            )
        )
    save(OUT / "detection.csv", [r for a, b in res for r in a])
    save(OUT / "contribution.csv", [r for a, b in res for r in b])
