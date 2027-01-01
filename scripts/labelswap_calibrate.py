"""Reproduce Nevin fixed-prior discriminants and validate a separate median approximation."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from external_labels import ROOT, cols
from scipy.optimize import least_squares
from scipy.special import expit, logit

DATA = ROOT / "data/labelswap"
OUT = ROOT / "results/labelswap"
FEATURES = ["G", "M20", "C", "A", "S", "n", "As"]
STAGES = ["maj_early", "maj_late", "maj_post", "min_early", "min_late", "min_post"]


def design(t):
    x = t[FEATURES].to_numpy(float)
    return np.column_stack(
        [np.ones(len(x)), x, *[x[:, j] * x[:, i] for i in range(7) for j in range(i)]]
    )


def classify(p):
    high = p.max(axis=1)
    pos = (p[:, 2] == high) & (high > 0.5) & ((p == high[:, None]).sum(axis=1) == 1)
    return np.select([pos, high < 0.5], [1.0, 0.0], default=np.nan)


def extract(path):
    raw = path / "Table_1.txt"
    assert (
        hashlib.md5(raw.read_bytes()).hexdigest() == "2ff306422fe7ab3b01b6df2157d68914"
    )
    m = pd.read_fwf(
        ROOT / "data/external/merger.txt",
        skiprows=85,
        header=None,
        names=list(cols),
        colspecs=[(l - 1, r) for l, r in cols.values()],
        dtype={"objid": str},
    )
    assert len(m) == 7669
    sdss = pd.read_csv(raw, sep="\t", dtype={"ID": str})
    t = sdss.iloc[:, 1:].copy()
    t.columns = ["objid", *FEATURES, "sn", "low", "outlier", "segmap"]
    assert t.objid.is_unique
    keep = set(m.objid)
    for file in sorted((path / "ld").glob("Table_4*")):
        name = file.name.split("_")
        k = name[2][:3] + "_" + name[4].split(".")[0].replace("postc", "post")
        q = (
            pd.read_csv(file, sep="\t", dtype={"ID": str})
            .iloc[:-1][["ID", "LD1"]]
            .rename(columns={"ID": "objid", "LD1": "ld_" + k})
        )
        keep.update(q.objid)
        t = t.merge(q, on="objid", how="left", validate="1:1")
    t[t.objid.isin(keep)].merge(
        m[["objid", *STAGES]].drop_duplicates(), on="objid", how="left", validate="1:1"
    ).to_csv(DATA / "ref.csv", index=False)
    t.query("low==0 and outlier==0 and segmap==0")[FEATURES + ["sn"]].quantile(
        [0, 0.001, 0.01, 0.5, 0.99, 0.999, 1]
    ).to_csv(OUT / "bounds.csv")


def fit():
    t = pd.read_csv(DATA / "ref.csv", dtype={"objid": str})
    real = pd.read_csv(ROOT / "data/reversal/main.csv", dtype={"objid": str}).dropna(
        subset=["objid"]
    )
    held = t.merge(
        real[["plateifu", "objid", "major_post", "fitmean"]], on="objid", validate="1:1"
    )
    assert len(held) == 1075
    y = classify(held[STAGES].values)
    np.testing.assert_allclose(y, held.major_post)
    train = t[~t.objid.isin(held.objid)].dropna(subset=STAGES)
    a = design(train)
    b = design(held)
    summary = []
    coeff = {}
    for k in STAGES:
        q = t.dropna(subset=["ld_" + k])
        xx = design(q)
        yy = q["ld_" + k].values
        tr = (np.arange(len(q)) % 5 != 0) & ~q.objid.isin(held.objid).values
        w = np.linalg.lstsq(xx[tr], yy[tr], rcond=None)[0]
        # Suppress round-off terms after identifying the active interactions.
        se = np.sqrt(np.diag(np.linalg.pinv(xx[tr].T @ xx[tr]))) * 0.000289
        use = abs(w) > 6 * se
        w[~use] = 0
        w[use] = np.linalg.lstsq(xx[tr][:, use], yy[tr], rcond=None)[0]
        err = abs(xx[~tr] @ w - yy[~tr])
        coeff["fixed_" + k] = w
        target = train[k].values
        init = np.linalg.lstsq(a, logit(target.clip(1e-8, 1 - 1e-8)), rcond=None)[0]

        def jac(v):
            p = expit(a @ v)
            return a * (p * (1 - p))[:, None]

        opt = least_squares(
            lambda v, target=target: expit(a @ v) - target, init, jac=jac, x_scale="jac"
        )
        assert opt.success
        coeff["median_" + k] = opt.x
        rec = {
            "stage": k,
            "train": tr.sum(),
            "test": sum(~tr),
            "ld_mae": err.mean(),
            "ld_max": err.max(),
            "median_train": len(train),
        }
        for mode in ["fixed", "median"]:
            p = expit(b @ coeff[mode + "_" + k])
            held[mode + "_" + k] = p
            rec[mode + "_mae"] = abs(p - held[k]).mean()
        summary.append(rec)
    pd.DataFrame(coeff).to_csv(OUT / "coeff.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "accuracy.csv", index=False)
    for mode in ["fixed", "median"]:
        p = held[[mode + "_" + k for k in STAGES]].values
        pred = classify(p)
        held[mode] = pred
        print(mode, pd.crosstab(np.nan_to_num(y, nan=-1), np.nan_to_num(pred, nan=-1)))
    held.to_csv(OUT / "real.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    fit()
