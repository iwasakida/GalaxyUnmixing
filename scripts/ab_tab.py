"""Per-galaxy map summaries and fixed-budget tabular classifiers."""

import json

import numpy as np
import sklearn
import xgboost
from ab_data import DATA, SEEDS, SETS, scalars
from size_features import spatial
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler


def features(maps):
    yy, xx = np.indices((64, 64)) - 31.5
    radius = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    valid = maps[:, :, 5] > 0
    out = [
        np.mean(
            [
                [spatial(np.expm1(img.astype(float))) for img in views]
                for views in maps[:, :, 0]
            ],
            axis=1,
        )
    ]
    for k in range(1, 6):
        cols = []
        for j in range(4):
            band = np.minimum((radius / 8).astype(int), 3) == j
            x = maps[:, :, k][:, :, band].astype(float)
            w = valid[:, :, band].astype(float) if k != 5 else np.ones_like(x)
            w /= w.sum(-1, keepdims=True).clip(1)
            mu = (x * w).sum(-1, keepdims=True)
            fluctuations = x - mu
            cols.extend(
                [
                    np.abs(mu[:, :, 0]) if k == 3 else mu[:, :, 0],
                    np.sqrt((w * fluctuations**2).sum(-1)),
                ]
            )
            for m in range(1, 5):
                a = m * theta[band]
                cols.append(
                    np.hypot(
                        (w * fluctuations * np.cos(a)).sum(-1),
                        (w * fluctuations * np.sin(a)).sum(-1),
                    )
                )
        out.append(np.stack(cols, axis=-1).mean(1))
    assert np.isfinite(out).all()
    return np.stack(out, axis=1)


def design(meta, feats, dflag, name):
    z = scalars(meta, dflag, np.arange(165)).astype(float)
    if name == "base":
        return z
    channels = (5,) if name == "mask" else SETS.get(name, SETS["all"])
    a = feats[:, channels].reshape(len(z), -1)
    return np.c_[z, a]


def residualize(x, n):
    if x.shape[1] == n:
        return x
    z, a = x[:, :n], x[:, n:]
    residual = a - LinearRegression().fit(z[:165], a[:165]).predict(z)
    return np.c_[z, StandardScaler().fit(residual[:165]).transform(residual)]


def run():
    d = np.load(DATA / "inputs.npz")
    a = features(d["maps"])
    np.save(DATA / "features.npy", a)
    preds = {}
    for name in [*SETS, "permute"]:
        for flag in (0, 1):
            x = design(d["meta"], a, flag, name)
            xr = residualize(x, 2 + flag)
            for seed in SEEDS:
                y = d["y"][:165]
                if name == "permute":
                    y = np.random.default_rng(seed).permutation(y)
                estimators = {
                    "LR": LogisticRegression(alpha=10, max_iter=2000),
                    "RF": RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        random_state=seed,
                        n_jobs=3,
                    ),
                    "XGB": xgboost.XGBClassifier(
                        n_estimators=100,
                        max_depth=2,
                        learning_rate=0.04,
                        min_child_weight=3,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        reg_lambda=3,
                        random_state=seed,
                        n_jobs=2,
                    ),
                }
                for key, model in estimators.items():
                    xx = xr if key == "LR" else x
                    model.fit(xx[:165], y)
                    preds[f"{key}_{name}_{flag}_{seed}"] = model.predict_proba(
                        xx[165:]
                    )[:, 1]
            print(name, flag, flush=True)
    np.savez(DATA / "tab.npz", **preds)
    (DATA / "versions.json").write_text(
        json.dumps(
            {
                "sklearn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "numpy": np.__version__,
            }
        )
    )


if __name__ == "__main__":
    run()
