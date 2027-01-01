"""Host-held-out detection, matched transfer and uncalibrated external rankings."""

import numpy as np
import pandas as pd
from activity_match import OUT, ROOT, sample, weights
from grad_rank import auc, interval, model
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

BASE = ["density_contrast", "age", "Z"]
CTRL = ["logM", "density_contrast", "level", "radial"]


def transform(x, z, mode):
    a = x[BASE].to_numpy().copy()
    b = z[BASE].to_numpy().copy()
    if mode == "residual":
        sc = StandardScaler().fit(x[CTRL])
        reg = Ridge(alpha=10).fit(sc.transform(x[CTRL]), a[:, 1:])
        a[:, 1:] -= reg.predict(sc.transform(x[CTRL]))
        b[:, 1:] -= reg.predict(sc.transform(z[CTRL]))
    elif mode == "augmented":
        a = x[BASE + ["level", "radial"]].to_numpy()
        b = z[BASE + ["level", "radial"]].to_numpy()
    elif mode == "controls":
        a = x[CTRL].to_numpy()
        b = z[CTRL].to_numpy()
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)


def support(a, b):
    # Count each host only once among neighbors.
    def distance(query, own):
        d = cdist(query, a).reshape(len(query), -1, 3).min(2)
        if own:
            d[np.arange(len(a)), np.arange(len(a)) // 3] = np.inf
        return np.partition(d, 4, axis=1)[:, 4]

    return distance(b, False) / np.quantile(distance(a, True), 0.95)


def paired_domain(a, b):
    n = len(b)
    assert len(a) == n * 3
    # Compare one projection per host to one observation, holding pairs together.
    scores = []
    for v in range(3):
        x = np.vstack([a[v::3], b])
        y = np.repeat([0, 1], n)
        p = np.zeros(n * 2)
        for seed in range(4):
            for tr, te in KFold(5, shuffle=True, random_state=1820 + seed).split(b):
                train = np.r_[tr, tr + n]
                test = np.r_[te, te + n]
                clf = RandomForestClassifier(
                    n_estimators=80, min_samples_leaf=3, random_state=1820 + seed
                )
                p[test] += clf.fit(x[train], y[train]).predict_proba(x[test])[:, 1] / 4
        scores.append(roc_auc_score(y, p))
    return scores


def evaluate(x, z, matched, tag):
    source = x.iloc[::3]
    y = (source.mu2 >= 0.25).to_numpy()
    folds = np.load(ROOT / "data/detection/LR_mu2.npz")
    assert source.fof.nunique() == len(y) and np.array_equal(y, folds["y"])
    fold = np.repeat(folds["fold"], 3)
    pos = (
        source.reset_index(drop=True)
        .reset_index()
        .set_index("sid")
        .loc[matched.sid, "index"]
        .to_numpy()
    )
    real = z.set_index("plateifu").index.get_indexer(matched.plateifu)
    assert min(real) >= 0
    sims = (pos[:, None] * 3 + np.arange(3)).ravel()
    assert np.array_equal(x.sid.to_numpy()[sims], np.repeat(matched.sid, 3))
    cat = z[["plateifu", "quality", "active"]].copy()
    cat["matched"] = cat.plateifu.isin(matched.plateifu)
    rows = []
    out = []
    domain = []
    rng = np.random.default_rng(1804)
    subsets = {
        "all": np.arange(len(y)),
        "matched": pos,
        "active": np.flatnonzero(
            x.groupby("sid", sort=False)[["sfr30_0", "sfr30_1"]]
            .mean()
            .sum(axis=1)
            .to_numpy()
            / 10 ** source.logM.to_numpy()
            >= 10**-11.5
        ),
    }
    draws = {}
    for name, idx in subsets.items():
        w = weights(len(idx), rng)
        valid = (w[:, y[idx]].sum(1) > 0) & (w[:, ~y[idx]].sum(1) > 0)
        draws[name] = w[valid]
    previous = {}
    for mode in ["base", "controls", "augmented", "residual"]:
        a, b = transform(x, z, mode)
        cat[mode + "_distance"] = support(a, b)
        if tag == "main":
            scores = paired_domain(a[sims], b[real])
            domain.append(
                {
                    "mode": mode,
                    "n": len(real),
                    "mean_auc": np.mean(scores),
                    "view0": scores[0],
                    "view1": scores[1],
                    "view2": scores[2],
                }
            )
        for kind in ["LR", "XGB"]:
            pred = np.zeros(len(x))
            for k in range(5):
                tr = fold != k
                train, test = transform(x[tr], x[~tr], mode)
                est = model(kind).fit(train, np.repeat(y, 3)[tr].astype(int))
                pred[~tr] = est.predict_proba(test)[:, 1]
            out.append(x[["sid", "view"]].assign(mode=mode, model=kind, pred=pred))
            for name, idx in subsets.items():
                p = pred.reshape(-1, 3)[idx]
                val = auc(y[idx], p, draws[name])
                if mode == "base":
                    previous[kind, name] = val
                diff = interval(val - previous[kind, name])
                rows.append(
                    {
                        "mode": mode,
                        "model": kind,
                        "subset": name,
                        "n": len(idx),
                        "positive": y[idx].sum(),
                        "ap": average_precision_score(np.repeat(y[idx], 3), p.ravel()),
                        **interval(val),
                        **{"delta_" + k: v for k, v in diff.items()},
                    }
                )
            score = (
                model(kind).fit(a, np.repeat(y, 3).astype(int)).predict_proba(b)[:, 1]
            )
            ok = cat.quality.to_numpy()
            cat.loc[ok, mode + "_" + kind] = (
                100 * (rankdata(score[ok]) - 0.5) / ok.sum()
            )
    if tag == "main":
        pd.DataFrame(rows).to_csv(OUT / "detection.csv", index=False)
        pd.DataFrame(domain).to_csv(OUT / "domain.csv", index=False)
        pd.concat(out).to_csv(OUT / "oof.csv", index=False)
    return cat


def main():
    matched = pd.read_csv(OUT / "assignments.csv").query(
        "case=='main' and stage=='both'"
    )
    x, z = sample(views=True)
    cat = evaluate(x, z, matched, "main")
    cols = []
    for mode in ["augmented", "residual"]:
        cols.extend([mode + "_" + kind for kind in ["LR", "XGB"]])
    cat["within"] = cat[["augmented_distance", "residual_distance"]].max(axis=1) <= 1
    cat["min_rank"] = cat[cols].min(axis=1)
    cat["mean_rank"] = cat[cols].mean(axis=1)
    cat["priority"] = cat.matched & cat.within & (cat.min_rank >= 80)
    cat = cat.merge(
        pd.read_csv(ROOT / "data/gradients/morphology.csv"),
        on="plateifu",
        how="left",
        validate="one_to_one",
    )
    cat.to_csv(OUT / "catalog.csv", index=False)
    checks = []
    rng = np.random.default_rng(1806)
    for group, df in [
        ("quality", cat[cat.quality]),
        ("matched", cat[cat.matched]),
        ("supported", cat[cat.matched & cat.within]),
    ]:
        for k in ["GZ2", "GZD"]:
            part = df.dropna(subset=[k])
            r = {"scope": group, "field": k, "n": len(part)}
            if len(part) >= 10 and part[k].nunique() > 1:
                a, b = [rankdata(part[c]) for c in ["mean_rank", k]]
                a -= a.mean()
                b -= b.mean()
                a /= np.linalg.norm(a)
                b /= np.linalg.norm(b)
                null = rng.permuted(np.tile(a, (20000, 1)), axis=1) @ b
                r.update(rho=a @ b, p=(1 + (abs(null) >= abs(a @ b)).sum()) / 20001)
            checks.append(r)
    pd.DataFrame(checks).to_csv(OUT / "zoo.csv", index=False)
    print(cat[cat.matched][["within", "priority"]].sum())
    print(cat[cat.priority][["plateifu", "min_rank"]])


if __name__ == "__main__":
    main()
