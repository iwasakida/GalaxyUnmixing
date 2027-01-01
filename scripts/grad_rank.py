"""Rank follow-up targets only where two noise treatments and two models agree."""

import numpy as np
import pandas as pd
from detect_fit import auc, interval
from grad_manga import COLS, DATA, OUT, ROOT
from memory_events import save
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def model(kind):
    if kind == "LR":
        return LogisticRegression(alpha=50, max_iter=500)
    return XGBClassifier(
        n_estimators=55,
        max_depth=2,
        min_child_weight=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.85,
        n_jobs=1,
        random_state=475,
    )


def overlap(x, z):
    # Fifth nearest projection after removing the same host's three projections.
    nn = NearestNeighbors(n_neighbors=8).fit(x)
    dist, idx = nn.kneighbors(x)
    threshold = np.quantile(
        np.sort(
            np.where(idx // 3 == np.arange(len(x))[:, None] // 3, np.inf, dist), axis=1
        )[:, 4],
        0.95,
    )
    return nn.kneighbors(z)[0][:, 4] / threshold


def drift(x, z):
    a = np.vstack([x, z])
    y = np.arange(len(a)) >= len(x)
    group = np.r_[np.arange(len(x)) // 3, np.arange(len(z)) + len(x)]
    p = np.zeros(len(a))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=475).split(
        a, y, group
    ):
        p[te] = (
            RandomForestClassifier(
                n_estimators=120, min_samples_leaf=6, random_state=475
            )
            .fit(a[tr], y[tr])
            .predict_proba(a[te])[:, 1]
        )
    return roc_auc_score(y, p)


def run(name, cols):
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    m = pd.read_csv(OUT / "observed.csv").query("quality==1").copy()
    q = pd.read_csv(DATA / "projected.csv")
    folds = np.load(ROOT / "data/detection/LR_mu2.npz")
    fold = np.repeat(folds["fold"], 3)
    y = np.repeat((g.mu2 >= 0.25).to_numpy(), 3)
    assert np.array_equal(y[::3], folds["y"])
    w = np.random.default_rng(475).multinomial(
        len(g), np.full(len(g), 1 / len(g)), size=3000
    )
    w = np.vstack([np.ones(len(g)), w])
    stats = []
    rank = []
    for mode in ["catalog", "floor"]:
        src = q[q.noise == mode]
        assert np.array_equal(src.sid, np.repeat(g.sid.to_numpy(), 3))
        x = src[cols].to_numpy()
        z = m[cols].to_numpy()
        scale = StandardScaler().fit(x)
        dist = overlap(scale.transform(x), scale.transform(z))
        m["distance_" + mode] = dist
        domain = drift(x, z)
        for kind in ["LR", "XGB"]:
            pred = np.zeros(len(x))
            for k in range(5):
                tr = fold != k
                scaler = StandardScaler().fit(x[tr])
                est = model(kind).fit(scaler.transform(x[tr]), y[tr].astype(int))
                pred[~tr] = est.predict_proba(scaler.transform(x[~tr]))[:, 1]
            a = auc(y[::3], pred.reshape(-1, 3), w)
            stats.append(
                {
                    "noise": mode,
                    "model": kind,
                    "domain_auc": domain,
                    "ap": average_precision_score(y, pred),
                    "overlap": int(sum(dist <= 1)),
                    **interval(a),
                }
            )
            score = (
                model(kind)
                .fit(scale.transform(x), y.astype(int))
                .predict_proba(scale.transform(z))[:, 1]
            )
            key = f"percentile_{kind}_{mode}"
            m[key] = 100 * (rankdata(score) - 0.5) / len(z)
            rank.append(key)
    m["in_support"] = m[["distance_floor", "distance_catalog"]].max(axis=1) <= 1
    m["worst_percentile"] = m[rank].min(axis=1)
    m["mean_percentile"] = m[rank].mean(axis=1)
    m["priority"] = m.in_support & (m.worst_percentile >= 80)
    m = m.sort_values(["priority", "in_support", "mean_percentile"], ascending=False)
    m["source_url"] = m.plateifu.map(
        lambda v: (
            f"https://data.sdss.org/sas/dr17/manga/spectro/pipe3d/v3_1_1/3.1.1/{v.split('-')[0]}/manga-{v}.Pipe3D.cube.fits.gz"
        )
    )
    cols = [
        "plateifu",
        "ra",
        "dec",
        "z",
        "log_mstar",
        "priority",
        "in_support",
        "mean_percentile",
        "worst_percentile",
    ]
    m = m[cols + [c for c in m.columns if c not in cols]]
    m.to_csv(OUT / f"{name}catalog.csv", index=False)
    m[m.priority].to_csv(OUT / f"{name}shortlist.csv", index=False)
    save(OUT / f"{name}transfer.csv", stats)
    print(m.in_support.sum(), m.priority.sum())
    print(m[cols].head(6).to_string(index=False))


if __name__ == "__main__":
    run("full_", COLS)
    run("radial_", [k for k in COLS if k.endswith("_contrast")])
