"""Count prediction with no D, time, ratio or donor properties as inputs."""

import numpy as np
from memory_bits import FIELDS
from memory_events import DATA, OUT, ROOT, read, save
from memory_stats import bins, slopes
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def predict(meta, a, y, tr, te):
    z = StandardScaler().fit(meta[tr]).transform(meta)
    if a is not None:
        residual = a - LinearRegression().fit(z[tr], a[tr]).predict(z)
        z = np.c_[z, StandardScaler().fit(residual[tr]).transform(residual)]
    return (
        LogisticRegression(alpha=10, max_iter=2000)
        .fit(z[tr], y[tr])
        .predict_proba(z[te])[:, 1]
    )


def run():
    data = np.load(ROOT / "data/ablation/inputs.npz")
    meta = data["meta"][:, :2]
    y = data["y"]
    a = np.load(ROOT / "data/ablation/features.npy")
    rows = [r for r in read(OUT / "events.csv") if r["rank"] == "1"]
    split = read(ROOT / "results/ablation/split.csv")
    assert [r["sid"] for r in rows] == [r["sid"] for r in split] and np.array_equal(
        y, [int(r["two"]) for r in rows]
    )
    cv = np.full((20, 220, 6), np.nan)
    folds = np.empty((20, 220), int)
    for rep in range(20):
        for fold, (tr, te) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=46 + rep).split(meta, y)
        ):
            folds[rep, te] = fold
            for k in range(6):
                cv[rep, te, k] = predict(meta, a[:, k] if k < 5 else None, y, tr, te)
    assert np.isfinite(cv).all()
    np.savez_compressed(DATA / "count_cv.npz", pred=cv, fold=folds)
    stored = {
        (r["model"], r["input"], r["sid"]): float(r["p"])
        for r in read(ROOT / "results/ablation/predictions.csv")
        if r["D"] == "0"
    }
    outputs = []
    summary = []
    for model in ["LR_cv", "LR", "RF", "XGB", "CNN"]:
        subset = rows if model == "LR_cv" else rows[165:]
        if model == "LR_cv":
            loss = ((cv - y[None, :, None]) ** 2).mean(0)
        else:
            p = np.array(
                [
                    [stored[model, k, r["sid"]] for k in FIELDS + ["base"]]
                    for r in subset
                ]
            )
            loss = (p - y[165:, None]) ** 2
        group = []
        for r, l in zip(subset, loss):
            group.append(
                {
                    **r,
                    "model": model,
                    "base_loss": l[5],
                    **{k: l[5] - l[j] for j, k in enumerate(FIELDS)},
                }
            )
        outputs += group
        summary.extend([{"model": model, **r} for r in bins(group, FIELDS)])
        if model == "LR_cv":
            valid = [r for r in group if np.isfinite(float(r["mu"]))]
            save(OUT / "count_slopes.csv", slopes(valid, FIELDS))
    save(OUT / "count_loss.csv", outputs)
    save(OUT / "count_bins.csv", summary)


if __name__ == "__main__":
    run()
