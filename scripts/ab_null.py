"""Post-hoc diagnostic of the RF permutation control, no tuning."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from ab_data import DATA, SEEDS, save
from ab_tab import design
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def one(rep):
    inp = np.load(DATA / "inputs.npz")
    y = inp["y"]
    x = design(inp["meta"], np.load(DATA / "features.npy"), 0, "all")
    probs = []
    for seed in SEEDS:
        shuffled = np.random.default_rng(seed + rep * 100).permutation(y[:165])
        rf = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=seed,
            n_jobs=1,
        )
        probs.append(rf.fit(x[:165], shuffled).predict_proba(x[165:])[:, 1])
    return {"rep": rep, "auc": roc_auc_score(y[165:], np.mean(probs, axis=0))}


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(one, range(101)))
    save("rf_null.csv", rows)
    a = np.array([r["auc"] for r in rows])
    print(
        a[0],
        np.quantile(a[1:], [0.025, 0.5, 0.975]),
        sum(a[1:] >= a[0]),
        sum(a[1:] >= 0.77655),
    )
