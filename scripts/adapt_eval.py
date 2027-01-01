"""Cross-fit target-to-source CORAL without access to target merger labels."""

import numpy as np
import pandas as pd
from adapt_mock import DATA, OUT, ROOT
from external_eval import auc_draws, bootstrap, interval, model
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

MODES = ["full", "noZ", "coral", "both"]
COLS = ["age", "Z", "youngmean", "younggrad", "fitmean", "fitgrad"]


def power(c, degree):
    e, v = np.linalg.eigh(c)
    return (v * np.maximum(e, 1e-8) ** degree) @ v.T


def align(a, b, fold):
    # Fit target moments only on other folds; regularize correlation in each domain.
    def standard(x):
        s = StandardScaler().fit(x)
        corr = np.cov(s.transform(x), rowvar=False, bias=True)
        return s, 0.95 * corr + 0.05 * np.eye(corr.shape[0])

    src, cs = standard(a)
    out = np.empty_like(b)
    for k in np.unique(fold):
        test = fold == k
        tar, ct = standard(b[~test])
        out[test] = src.inverse_transform(
            tar.transform(b[test]) @ power(ct, -0.5) @ power(cs, 0.5)
        )
    return out


def predict(x, z, cols, seed=2101):
    y = (x.mu2 >= 0.25).astype(int).values
    assert x.fof.nunique() == 420 and len(x) == 1260 and y.sum() == 213
    out = z[["plateifu", "mangaid"]].copy()
    fold = np.zeros(len(z), dtype=int)
    for k, (_, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(z)):
        fold[test] = k
    out["fold"] = fold
    for drop in [False, True]:
        fields = [k for k in cols if not (drop and k == "Z")]
        sc = StandardScaler().fit(x[fields])
        a = sc.transform(x[fields])
        b = sc.transform(z[fields])
        c = align(a, b, fold)
        for kind in ["LR", "XGB"]:
            est = model(kind).fit(a, y)
            for suffix, test in zip(
                ["noZ", "both"] if drop else ["full", "coral"], [b, c]
            ):
                out[kind + "_" + suffix] = est.predict_proba(test)[:, 1]
    return out


def cases():
    x = pd.read_csv(DATA / "mock.csv")
    z = pd.read_csv(DATA / "real.csv", dtype={"objid": str})
    for tag, psf in [
        ("main", 0.5),
        ("wide", 0.5),
        ("sharp", 0.3),
        ("blur", 0.8),
        ("short", 0.5),
    ]:
        yield (
            tag,
            x[x.psf == psf],
            z[z.wide if tag == "wide" else z.main].reset_index(drop=True),
            COLS[:-2] if tag == "short" else COLS,
        )
    p = ROOT / "results/history"
    prev = pd.read_csv(ROOT / "results/external/labels.csv", dtype={"objid": str})
    obs = (
        pd.read_csv(p / "real.csv")
        .query("quality")
        .merge(
            prev[
                [
                    "plateifu",
                    "major_post",
                    "major_all",
                    "any_post",
                    "any_all",
                    "tidal",
                    "z",
                ]
            ],
            validate="1:1",
        )
    )
    yield (
        "original",
        pd.read_csv(p / "mock.csv"),
        obs,
        ["density_contrast", "age", "Z", "level", "radial", "fitmean", "fitgrad"],
    )


def match(q):
    pos = q[q.major_post == 1]
    neg = q[q.major_post == 0]
    ds = np.array(
        [
            (pos[k].values[:, None] - neg[k].values) / tol
            for k, tol in [("logM", 0.1), ("z", 0.01)]
        ]
    )
    cost = np.where((abs(ds) <= 1).all(axis=0), (ds**2).sum(axis=0), 1e6)
    i, j = linear_sum_assignment(cost)
    ok = cost[i, j] < 1e6
    return pos.iloc[i[ok]], neg.iloc[j[ok]]


def evaluate(q, label, tag, draws):
    t = q.dropna(subset=[label])
    y = t[label].values == 1
    w = bootstrap(y, np.random.default_rng(2102), draws)
    for kind in ["LR", "XGB"]:
        vals = {}
        for mode in MODES:
            p = t[kind + "_" + mode].values
            a = auc_draws(y, p, w)
            assert np.isclose(a[0], roc_auc_score(y, p))
            vals[mode] = a
            for ref in ["full", "noZ", "coral"] if mode == "both" else ["full"]:
                diff = a - vals[ref]
                lo, hi = np.quantile(diff[1:], [0.025 / 3, 1 - 0.025 / 3])
                yield {
                    "sample": tag,
                    "label": label,
                    "model": kind,
                    "mode": mode,
                    "ref": ref,
                    "n": len(t),
                    "pos": y.sum(),
                    "neg": (~y).sum(),
                    "ap": average_precision_score(y, p),
                    "adjusted_lo": lo,
                    "adjusted_hi": hi,
                    **interval(a),
                    **{"delta_" + k: v for k, v in interval(diff).items()},
                }


def run():
    rows = []
    scores = []
    paired = []
    sensitivity = []
    for tag, x, z, cols in cases():
        print(tag, len(z), flush=True)
        pred = predict(x, z, cols)
        q = z.merge(pred, on=["mangaid", "plateifu"], validate="1:1")
        scores.append(pred.assign(sample=tag))
        if tag == "original":
            prev = (
                pd.read_csv(ROOT / "results/external/scores.csv")
                .set_index("plateifu")
                .loc[q.plateifu]
            )
            for kind in ["LR", "XGB"]:
                np.testing.assert_allclose(q[kind + "_full"], prev["spatial_" + kind])
        for label in (
            ["major_post", "major_all", "any_post", "any_all", "tidal"]
            if tag == "main"
            else ["major_post"]
        ):
            rows.extend(
                evaluate(q, label, tag, 10000 if label == "major_post" else 3000)
            )
        if tag == "main":
            a, b = match(q)
            pd.DataFrame({"pos": a.plateifu.values, "neg": b.plateifu.values}).to_csv(
                OUT / "matched.csv", index=False
            )
            w = np.random.default_rng(2103).multinomial(
                len(a), np.ones(len(a)) / len(a), size=10000
            ) / len(a)
            for kind in ["LR", "XGB"]:
                for mode in MODES:
                    k = kind + "_" + mode
                    d = a[k].values - b[k].values
                    val = (d > 0) + 0.5 * (d == 0)
                    if mode == "full":
                        base = val
                    paired.append(
                        {
                            "model": kind,
                            "mode": mode,
                            "pairs": len(a),
                            "concordance": val.mean(),
                            **interval(np.r_[(val - base).mean(), w @ (val - base)]),
                        }
                    )
            for seed in range(2104, 2114):
                s = predict(x, z, cols, seed)
                mask = z.major_post.notna()
                for kind in ["LR", "XGB"]:
                    for mode in MODES:
                        sensitivity.append(
                            {
                                "seed": seed,
                                "model": kind,
                                "mode": mode,
                                "auc": roc_auc_score(
                                    z.major_post[mask], s.loc[mask, kind + "_" + mode]
                                ),
                            }
                        )
    pd.concat(scores).to_csv(OUT / "scores.csv", index=False)
    for name, records in [
        ("metrics", rows),
        ("pairs", paired),
        ("splits", sensitivity),
    ]:
        pd.DataFrame(records).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    run()
