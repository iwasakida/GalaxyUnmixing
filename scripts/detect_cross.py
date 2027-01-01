"""Frozen z=0 TNG100 classifiers on shared global fields in four other simulations."""

import hashlib

import numpy as np
import pandas as pd
from detect_data import DATA, OUT, ROOT, save
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SOURCES = {
    "TNG100": ("tree", "pruned"),
    "SIMBA": ("cross_simba", "cross_simba"),
    "Astrid": ("cross_astrid", "cross_astrid"),
    "Illustris-1": ("cross_illustris1", "cross_illustris1"),
    "TNG300": ("tng300", "tng300_pruned"),
}
COLS = ["log_mstar", "log_re_kpc", "log_ssfr_total", "f_gas", "log_zstar"]


def label(n, mu, start, end):
    # Slots contain zero padding, which must never be interpreted as an equal-mass merger.
    return ((n[:, start:end] > 0) & (mu[:, start:end, 0] >= np.log10(0.25))).any(1)


def prepare(base):
    datasets = []
    manifest = []
    for name, (meta, tree) in SOURCES.items():
        a = base / f"{meta}_metadata.parquet"
        b = base / f"{tree}_trees.npz"
        for p in (a, b):
            manifest.append(
                {
                    "path": str(p.relative_to(ROOT.parent)),
                    "bytes": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
            )
        d = pd.read_parquet(a)
        raw = np.load(b)
        np.testing.assert_allclose(raw["t_grid"], np.arange(0, 7.5, 0.5))
        use = (d.z_obs.abs() < 0.01) & raw["valid_mask"][:, 1:9].astype(bool).all(1)
        d = d.loc[use].copy()
        mp = raw["mpb_features"][use, 0]
        np.testing.assert_allclose(mp[:, 3], d.log_zstar, atol=1e-5)
        np.testing.assert_allclose(mp[:, 1], d.f_gas, atol=1e-5)
        d["log_ssfr_total"] = mp[:, 2]
        d["simulation"] = name
        if name != "TNG100":
            d["split"] = "external"
        if "cv_box" not in d:
            d["cv_box"] = "none"
        if "fof_id" not in d:
            d["fof_id"] = -1
        assert not d.duplicated(["cv_box", "subfind_id"]).any()
        for key, i, j in [("major2", 1, 5), ("major4", 1, 9), ("past2", 2, 5)]:
            d[key] = label(
                raw["n_mergers"][use], raw["merger_log_mu"][use], i, j
            ).astype(int)
        datasets.append(
            d[
                [
                    "simulation",
                    "split",
                    "subfind_id",
                    "fof_id",
                    "cv_box",
                    "is_central",
                    *COLS,
                    "major2",
                    "major4",
                    "past2",
                ]
            ]
        )
    save(OUT / "source_hashes.csv", manifest)
    return pd.concat(datasets, ignore_index=True)


def evaluate(y, p, w):
    a = p[y, None]
    b = p[None, ~y]
    c = (a > b) + 0.5 * (a == b)
    auc = ((w[:, y] @ c) * w[:, ~y]).sum(1) / (w[:, y].sum(1) * w[:, ~y].sum(1))
    lo, hi = np.quantile(auc, [0.025, 0.975])
    return {
        "auc": auc[0],
        "lo": lo,
        "hi": hi,
        "ap": average_precision_score(y, p),
        "observed": y.mean(),
        "predicted": p.mean(),
        "bias": (p - y).mean(),
        "brier": np.mean((p - y) ** 2),
    }


def main():
    path = DATA / "global.csv"
    if not path.exists():
        prepare(ROOT.parent / "MergerTreeInfoLimit/data/derived").to_csv(
            path, index=False
        )
    d = pd.read_csv(path)
    source = d.simulation == "TNG100"
    assert d[source].groupby("fof_id").split.nunique().max() == 1
    train = (d.split == "train").to_numpy()
    output = []
    perbox = []
    for task in ["major2", "major4", "past2"]:
        y = d[task].to_numpy(bool)
        for model in ["LR", "XGB"]:
            for case in ["mass_size", "all"]:
                x = d[COLS[:2] if case == "mass_size" else COLS].to_numpy()
                assert np.isfinite(x).all()
                if model == "LR":
                    x = StandardScaler().fit(x[train]).transform(x).clip(-5, 5)
                    est = LogisticRegression(alpha=10, max_iter=500)
                else:
                    est = XGBClassifier(
                        n_estimators=55,
                        max_depth=2,
                        learning_rate=0.06,
                        min_child_weight=5,
                        random_state=472,
                        n_jobs=1,
                    )
                p = (
                    est.fit(x[train], y[train].astype(int))
                    .predict_proba(x)[:, 1]
                    .astype(float)
                )
                d[f"{task}_{model}_{case}"] = np.where(train, np.nan, p)
                for name in SOURCES:
                    use = (
                        (d.simulation == name) & d.split.isin(["test", "external"])
                    ).to_numpy()
                    yy, pp = y[use], p[use]
                    groups = (
                        d.fof_id[use].to_numpy()
                        if name in ["TNG100", "TNG300"]
                        else np.arange(len(yy))
                    )
                    units, ix = np.unique(groups, return_inverse=True)
                    rng = np.random.default_rng(472)
                    w = rng.multinomial(
                        len(units), np.ones(len(units)) / len(units), size=1000
                    )[:, ix]
                    w = np.vstack(
                        [
                            np.ones(len(yy)),
                            w[(w[:, yy].sum(1) > 0) & (w[:, ~yy].sum(1) > 0)],
                        ]
                    )
                    meta = {
                        "task": task,
                        "model": model,
                        "inputs": case,
                        "simulation": name,
                        "n": len(yy),
                        "positive": yy.sum(),
                    }
                    output.append(
                        {
                            **meta,
                            **evaluate(yy, pp, w),
                            "train_prior": y[train].mean(),
                            "train_brier_ref": np.mean((y[train].mean() - yy) ** 2),
                        }
                    )
                    if name in ["SIMBA", "Astrid"] and case == "all":
                        box = d.cv_box[use].to_numpy()
                        for b in np.unique(box):
                            sub = box != b
                            if len(np.unique(yy[sub])) == 2:
                                perbox.append(
                                    {
                                        **meta,
                                        "omitted": b,
                                        "kept": sub.sum(),
                                        **evaluate(
                                            yy[sub], pp[sub], np.ones((1, sub.sum()))
                                        ),
                                    }
                                )
    save(OUT / "cross.csv", output)
    save(OUT / "box_sensitivity.csv", perbox)
    d[~train].to_csv(DATA / "external_predictions.csv", index=False)


if __name__ == "__main__":
    main()
