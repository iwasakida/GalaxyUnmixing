"""Switch labels on identical simulated rows, bootstrapping host galaxies."""

from functools import lru_cache

import numpy as np
import pandas as pd
from labelswap_calibrate import FEATURES, OUT, ROOT, STAGES, classify, design
from scipy.special import expit
from sklearn.metrics import roc_auc_score


@lru_cache
def draws(n):
    return np.vstack(
        [
            np.ones(n),
            np.random.default_rng(2302).multinomial(n, np.ones(n) / n, size=4000),
        ]
    )


def interval(v):
    lo, hi = np.nanquantile(v[1:], [0.025, 0.975])
    return {"value": v[0], "lo": lo, "hi": hi}


def summary(t, key, case, mode):
    use = t.dropna(subset=[key]).copy()
    y = use[key].values
    f = 100 * use.fitmean.values
    ids, idx = np.unique(use.sid, return_inverse=True)
    w = draws(len(ids))

    def mean(mask):
        denom = w @ np.bincount(idx, mask.astype(float), minlength=len(ids))
        num = w @ np.bincount(idx, f * mask, minlength=len(ids))
        return np.divide(num, denom, out=np.full(len(w), np.nan), where=denom > 0)

    if min(sum(y == 1), sum(y == 0)) < 2:
        return []
    pos, neg = mean(y == 1), mean(y == 0)
    delta = pos - neg
    rec = {
        "case": case,
        "mode": mode,
        "hosts": len(ids),
        "pos": sum(y == 1),
        "neg": sum(y == 0),
        "p_hosts": use.loc[y == 1, "sid"].nunique(),
        "n_hosts": use.loc[y == 0, "sid"].nunique(),
        "positive": pos[0],
        "negative": neg[0],
        **interval(delta),
    }
    if case == "observed":
        return [rec]
    rows = []
    for period in [2, 1]:
        truth = use[f"mu{period}"].values >= 0.25
        if truth.sum() == 0:
            continue
        base = mean(truth) - mean(~truth)
        ok = np.isfinite(base + delta)
        rows.append(
            {
                **rec,
                "period": period,
                "valid": sum(ok) - 1,
                "tree_pos": truth.sum(),
                "purity": truth[y == 1].mean(),
                "contamination": truth[y == 0].mean(),
                "sign_flip": np.mean((base[ok][1:] > 0) & (delta[ok][1:] < 0)),
                **{"tree_" + k: v for k, v in interval(base).items()},
                **{"diff_" + k: v for k, v in interval(delta - base).items()},
            }
        )
    return rows


def run():
    coef = pd.read_csv(OUT / "coeff.csv")
    obs = pd.read_csv(OUT / "real.csv", dtype={"objid": str}).rename(
        columns={"plateifu": "sid"}
    )
    sim = pd.read_csv(ROOT / "data/reversal/sim.csv")[["sid", "mu1", "mu2", "fitmean"]]
    bounds = pd.read_csv(OUT / "bounds.csv", index_col=0)
    rows = summary(obs, "major_post", "observed", "catalog")
    scores = []
    for mode in ["fixed", "median"]:
        rows.extend(summary(obs, mode, "observed", mode))
    for case in ["main", "deep", "blur", "stat"]:
        d = pd.read_csv(OUT / ("main.csv" if case == "stat" else case + ".csv")).merge(
            sim, on="sid", validate="m:1"
        )
        assert len(d) == 1260 and not d.duplicated(["sid", "view"]).any()
        if case == "stat":
            d["n"] = d.stat_n
        good = (
            (d.edge == 0)
            & (d.sn >= 2.5)
            & (d[FEATURES] >= bounds.loc[0, FEATURES]).all(axis=1)
            & (d[FEATURES] <= bounds.loc[1, FEATURES]).all(axis=1)
        )
        d["good"] = good
        strict = (
            good
            & (d.flag == 0)
            & (d[FEATURES] >= bounds.loc[0.001, FEATURES]).all(axis=1)
            & (d[FEATURES] <= bounds.loc[0.999, FEATURES]).all(axis=1)
        )
        d["strict"] = strict
        for mode in ["fixed", "median"]:
            keys = [mode + "_" + k for k in STAGES]
            p = expit(design(d) @ coef[keys].values)
            d[keys] = p
            d[mode] = classify(p)
            rows.extend(summary(d[good], mode, case, mode))
            if case == "main":
                for name, m in [
                    ("strict", strict),
                    ("all", d[FEATURES].notna().all(axis=1)),
                ] + [(f"view{v}", good & (d.view == v)) for v in range(3)]:
                    rows.extend(summary(d[m], mode, name, mode))
                vote = d[good].groupby("sid")[mode].agg(["sum", "count"])
                label = np.select(
                    [vote["sum"] >= 2, vote["count"] - vote["sum"] >= 2],
                    [1.0, 0.0],
                    default=np.nan,
                )
                rows.extend(
                    summary(
                        sim.merge(vote.assign(vote=label), on="sid"),
                        "vote",
                        "vote",
                        mode,
                    )
                )
                print(
                    mode,
                    good.sum(),
                    strict.sum(),
                    d.loc[good, mode].value_counts(dropna=False).to_dict(),
                    roc_auc_score(d.loc[good, "mu2"] >= 0.25, p[good, 2]),
                )
        scores.append(d.assign(case=case))
    pd.concat(scores).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)


if __name__ == "__main__":
    run()
