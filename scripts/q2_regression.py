"""Auxiliary donor-share regression with out-of-fold predictions only in training FoFs."""

import json

import h5py
import numpy as np
from count_data import OUT, derived, save
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(r):
    sid = r["sid"]
    with h5py.File(derived / f"maps_{sid}.h5") as f:
        x = np.stack([f[p + "/input"][:] for p in ("xy", "yz", "zx")])
    y, xcoord = np.indices((64, 64))
    radii = np.hypot(y - 31.5, xcoord - 31.5)
    profile = []
    for lower in range(0, 32, 4):
        cells = (radii >= lower) & (radii < lower + 4)
        values = x[:, :, cells]
        avg = np.average(
            values,
            axis=2,
            weights=np.broadcast_to(values[:, 0:1, :].clip(1e-20), values.shape),
        )
        avg[:, 0] = np.log10(1 + values[:, 0].mean(axis=-1))
        profile.extend(avg.mean(axis=0))
    return profile


if __name__ == "__main__":
    records = [json.loads(p.read_text()) for p in sorted(OUT.glob("label_*.json"))]
    records = [
        r
        for r in records
        if r["split"] == "train"
        and r["decision"] != "coverage"
        and r["D_over_M"] >= 0.1
    ]
    X = np.array([features(r) for r in records])
    y = np.array([r["q2"] for r in records])
    result = []
    for fold, (tr, va) in enumerate(
        KFold(n_splits=5, shuffle=True, random_state=46).split(y)
    ):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10))
        pred = reg.fit(X[tr], y[tr]).predict(X[va]).clip(0, 0.5)
        for i, p in zip(va, pred):
            result.append(
                {
                    "sid": records[i]["sid"],
                    "fold": fold,
                    "q2": y[i],
                    "ridge": p,
                    "baseline": np.median(y[tr]),
                }
            )
    save("q2_train_only.csv", result)
    print(
        len(result),
        {
            m: float(np.mean([abs(r[m] - r["q2"]) for r in result]))
            for m in ["ridge", "baseline"]
        },
    )
