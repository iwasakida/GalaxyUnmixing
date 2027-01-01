"""Paired held-out tests with identical host folds and Step 18 reference predictions."""

import numpy as np
import pandas as pd
from activity_match import weights
from activity_transfer import BASE, CTRL, Ridge, StandardScaler, support, transform
from grad_rank import auc, interval, model
from history_fetch import OUT, ROOT
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def design(x, z, mode):
    if mode in ["augmented", "residual"]:
        return transform(x, z, mode)
    if mode == "adjust":
        ctrl = CTRL + ["fitmean", "fitgrad"]
        sc = StandardScaler().fit(x[ctrl])
        reg = Ridge(alpha=10).fit(sc.transform(x[ctrl]), x[BASE[1:]])

        def arr(q):
            return np.column_stack(
                [q[BASE[0]], q[BASE[1:]].values - reg.predict(sc.transform(q[ctrl]))]
            )

        a, b = arr(x), arr(z)
    else:
        k = "alt" if mode == "particle" else "fit"
        cols = (
            BASE
            + ["level", "radial", k + "mean"]
            + ([] if mode == "mean" else [k + "grad"])
        )
        a, b = x[cols], z[cols]
    sc = StandardScaler().fit(a)
    return sc.transform(a), sc.transform(b)


def run():
    x = pd.read_csv(OUT / "mock.csv")
    z = pd.read_csv(OUT / "real.csv")
    h = x.iloc[::3]
    y = h.mu2.values >= 0.25
    f = np.load(ROOT / "data/detection/LR_mu2.npz")
    assert (
        np.array_equal(y, f["y"])
        and h.fof.nunique() == len(y)
        and np.array_equal(np.repeat(h.sid, 3), x.sid)
    )
    folds = np.repeat(f["fold"], 3)
    prior = ROOT / "results/activity"
    old = pd.read_csv(prior / "oof.csv")
    subset = {
        "all": np.arange(len(y)),
        "step18": np.flatnonzero(
            h.sid.isin(
                pd.read_csv(prior / "assignments.csv")
                .query("case=='main' and stage=='both'")
                .sid
            )
        ),
    }
    for group, q in (
        pd.read_csv(OUT / "assignments.csv")
        .query("proxy=='fit' and tol==0.05 and stage=='spatial'")
        .groupby("group")
    ):
        subset[group] = np.flatnonzero(h.sid.isin(q.sid))
    draws = {}
    rng = np.random.default_rng(1902)
    for name, i in subset.items():
        w = weights(len(i), rng)
        draws[name] = w[(w[:, y[i]].sum(1) > 0) & (w[:, ~y[i]].sum(1) > 0)]
        print(name, len(i), sum(y[i]))
    rows = []
    oof = []
    scores = {}
    cat = z[["plateifu", "quality"]].copy()
    ok = z.quality.values
    for mode in ["augmented", "mean", "spatial", "particle", "residual", "adjust"]:
        splits = []
        for k in range(5):
            tr = folds != k
            splits.append((tr, *design(x[tr], x[~tr], mode)))
        if mode in ["spatial", "adjust"]:
            a, b = design(x, z, mode)
            cat[mode + "_support"] = support(a, b)
        for kind in ["LR", "XGB"]:
            p = np.zeros(len(x))
            for tr, train, test in splits:
                p[~tr] = (
                    model(kind)
                    .fit(train, np.repeat(y, 3)[tr].astype(int))
                    .predict_proba(test)[:, 1]
                )
            if mode in ["augmented", "residual"]:
                assert np.allclose(p, old.query("mode==@mode and model==@kind").pred)
            if mode in ["spatial", "adjust"]:
                s = (
                    model(kind)
                    .fit(a, np.repeat(y, 3).astype(int))
                    .predict_proba(b)[:, 1]
                )
                cat.loc[ok, mode + "_" + kind] = (
                    100 * (rankdata(s[ok]) - 0.5) / ok.sum()
                )
            oof.append(x[["sid", "view"]].assign(mode=mode, model=kind, pred=p))
            for name, i in subset.items():
                if min(sum(y[i]), sum(~y[i])) < 2:
                    continue
                q = p.reshape(-1, 3)[i]
                val = auc(y[i], q, draws[name])
                scores[mode, kind, name] = val
                for ref in (
                    ["augmented", "mean"]
                    if mode == "spatial"
                    else ["residual"]
                    if mode in ["adjust", "residual"]
                    else ["augmented"]
                ):
                    diff = val - scores[ref, kind, name]
                    rows.append(
                        dict(
                            subset=name,
                            n=len(i),
                            pos=y[i].sum(),
                            model=kind,
                            mode=mode,
                            ref=ref,
                            ap=average_precision_score(np.repeat(y[i], 3), q.ravel()),
                            **interval(val),
                            **{"delta_" + k: v for k, v in interval(diff).items()},
                        )
                    )
    cat["supported"] = ok & (cat.spatial_support <= 1) & (cat.adjust_support <= 1)
    cat["consensus"] = cat.supported & (
        cat[["spatial_LR", "spatial_XGB", "adjust_LR", "adjust_XGB"]] >= 80
    ).all(axis=1)
    print(cat[["supported", "consensus"]].sum())
    cat.to_csv(OUT / "ranks.csv", index=False)
    pd.concat(oof).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "detection.csv", index=False)


if __name__ == "__main__":
    run()
