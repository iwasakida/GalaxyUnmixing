"""Exploratory diagnostics for population shifts and alternative adaptation."""

import numpy as np
import pandas as pd
from adapt_eval import (
    MODES,
    OUT,
    align,
    auc_draws,
    bootstrap,
    cases,
    evaluate,
    interval,
    match,
    model,
)
from sklearn.preprocessing import StandardScaler


def quantile_map(a, b, fold):
    out = np.empty_like(b)
    for k in np.unique(fold):
        mask = fold == k
        for j in range(a.shape[1]):
            ref = np.sort(b[~mask, j])
            v = b[mask, j]
            rank = (
                np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right")
            ) / (2 * len(ref))
            out[mask, j] = np.quantile(a[:, j], rank)
    return out


def run():
    _tag, x, z, fields = next(cases())
    saved = pd.read_csv(OUT / "scores.csv").query('sample=="main"')
    q = z.merge(saved, on=["plateifu", "mangaid"], validate="1:1")
    q["agree"] = q.major_post.where(q.major_post == q.major_all)
    a, b = match(q)
    means = []
    x = x.copy()
    x["major_post"] = (x.mu2 >= 0.25).astype(int)
    for cohort, r in [
        ("sim", x.groupby("sid").mean(numeric_only=True)),
        ("observed", q),
        ("matched", pd.concat([a, b])),
        ("agreement", q[q.agree.notna()]),
    ]:
        for key in fields + ["logM"]:
            u = r.loc[r.major_post == 1, key].values
            v = r.loc[r.major_post == 0, key].values
            w = bootstrap(
                np.arange(len(u) + len(v)) < len(u), np.random.default_rng(2120)
            )
            means.append(
                {
                    "sample": cohort,
                    "key": key,
                    "pos": len(u),
                    "neg": len(v),
                    "positive": u.mean(),
                    "negative": v.mean(),
                    **interval(w[0] @ u - w[1] @ v),
                }
            )
    pd.DataFrame(means).to_csv(OUT / "differences.csv", index=False)
    rows = list(evaluate(q, "agree", "agreement", 10000))
    fold = q.fold.values
    t = q.copy()
    alignment = []
    for drop in [False, True]:
        use = [k for k in fields if not (drop and k == "Z")]
        sc = StandardScaler().fit(x[use])
        src = sc.transform(x[use])
        tar = sc.transform(q[use])
        adj = quantile_map(src, tar, fold)
        for mode, arr in [
            ("raw", tar),
            ("coral", align(src, tar, fold)),
            ("quantile", adj),
        ]:
            alignment.append(
                {
                    "noZ": drop,
                    "method": mode,
                    "mean_distance": np.linalg.norm(arr.mean(0) - src.mean(0)),
                    "cov_distance": np.linalg.norm(np.cov(arr.T) - np.cov(src.T)),
                }
            )
        for kind in ["LR", "XGB"]:
            t[kind + ("_both" if drop else "_coral")] = (
                model(kind).fit(src, x.major_post.values).predict_proba(adj)[:, 1]
            )
    for r in evaluate(t, "major_post", "quantile", 10000):
        if r["mode"] in ["both", "coral"] and r["ref"] == "full":
            r["mode"] = (
                r["mode"].replace("coral", "quantile").replace("both", "quantile_noZ")
            )
            rows.append(r)
    short = (
        pd.read_csv(OUT / "scores.csv")
        .query('sample=="short"')
        .set_index("plateifu")
        .loc[q.plateifu]
    )
    ok = q.major_post.notna().values
    y = q.major_post.values[ok] == 1
    w = bootstrap(y, np.random.default_rng(2102))
    for kind in ["LR", "XGB"]:
        for mode in MODES:
            key = kind + "_" + mode
            diff = auc_draws(y, q[key].values[ok], w) - auc_draws(
                y, short[key].values[ok], w
            )
            rows.append(
                {
                    "sample": "history_gain",
                    "model": kind,
                    "mode": mode,
                    **{"delta_" + k: v for k, v in interval(diff).items()},
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "audit.csv", index=False)
    pd.DataFrame(alignment).to_csv(OUT / "alignment.csv", index=False)


if __name__ == "__main__":
    run()
