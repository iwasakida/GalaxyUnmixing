"""Frozen TNG models. No observational label is passed to fit or preprocessing."""

import numpy as np
import pandas as pd
from external_labels import OUT, ROOT
from history_detect import design, interval, model, rankdata, support
from sklearn.metrics import average_precision_score, roc_auc_score

MODES = ["augmented", "mean", "spatial"]
KINDS = ["LR", "XGB"]


def scores():
    p = ROOT / "results/history"
    x = pd.read_csv(p / "mock.csv")
    z = pd.read_csv(p / "real.csv").query("quality").reset_index(drop=True)
    prev = pd.read_csv(p / "ranks.csv").set_index("plateifu").loc[z.plateifu]
    y = (x.mu2 >= 0.25).astype(int)
    assert x.fof.nunique() == 420 and y.sum() == 71 * 3
    out = z[["plateifu", "fitmean", "fitgrad", "level", "radial"]].copy()
    for mode in MODES:
        a, b = design(x, z, mode)
        out[mode + "_distance"] = support(a, b)
        for kind in KINDS:
            key = mode + "_" + kind
            pred = model(kind).fit(a, y.values).predict_proba(b)[:, 1]
            out[key] = pred
            if mode == "spatial":
                np.testing.assert_allclose(
                    100 * (rankdata(pred) - 0.5) / len(z), prev[key]
                )
    out["common"] = out[[m + "_distance" for m in MODES]].max(axis=1) <= 1
    out.to_csv(OUT / "scores.csv", index=False)
    return out


def bootstrap(y, rng, n=10000):
    return [
        np.vstack([np.ones(k), rng.multinomial(k, np.ones(k) / k, size=n)]) / k
        for k in [y.sum(), (~y).sum()]
    ]


def auc_draws(y, p, w):
    diff = p[y, None] - p[~y]
    return ((w[0] @ ((diff > 0) + 0.5 * (diff == 0))) * w[1]).sum(axis=1)


def run():
    d = scores().merge(
        pd.read_csv(OUT / "labels.csv", dtype={"objid": str}),
        validate="1:1",
        on="plateifu",
    )
    assert len(d) == 158
    rng = np.random.default_rng(2001)
    records = []
    checks = []
    print("support", d.common.sum())
    for key in [
        "major_post",
        "any_post",
        "major_all",
        "any_all",
        "tidal",
        "major_post_wide",
        "major_all_wide",
    ]:
        for scope, part in [("all", d), ("common", d[d.common])]:
            q = part.dropna(subset=[key])
            y = q[key].astype(bool).values
            print(key, scope, len(q), y.sum())
            if min(y.sum(), (~y).sum()) < 2:
                continue
            w = bootstrap(y, rng)
            for kind in KINDS:
                vals = {}
                for mode in MODES:
                    p = q[mode + "_" + kind].values
                    a = auc_draws(y, p, w)
                    assert abs(a[0] - roc_auc_score(y, p)) < 1e-10
                    vals[mode] = a
                    for ref in (
                        ["augmented", "mean"] if mode == "spatial" else ["augmented"]
                    ):
                        delta = a - vals[ref]
                        records.append(
                            dict(
                                label=key,
                                scope=scope,
                                n=len(y),
                                pos=y.sum(),
                                neg=(~y).sum(),
                                model=kind,
                                mode=mode,
                                ref=ref,
                                ap=average_precision_score(y, p),
                                **interval(a),
                                **{"delta_" + k: v for k, v in interval(delta).items()},
                            )
                        )
                if key == "major_post" and scope == "all":
                    for i, pid in enumerate(q.plateifu):
                        keep = np.arange(len(q)) != i
                        a, b = [
                            roc_auc_score(y[keep], q[k + "_" + kind].values[keep])
                            for k in ["augmented", "spatial"]
                        ]
                        checks.append({"model": kind, "omit": pid, "delta": b - a})
    pd.DataFrame(records).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "jackknife.csv", index=False)
    rows = []
    for label in ["GZ2", "GZD", "votes", "maj_post"]:
        q = d.dropna(subset=[label])
        for kind in KINDS:
            rows.append(
                dict(
                    label=label,
                    n=len(q),
                    model=kind,
                    **{m: q[label].corr(q[m + "_" + kind], "spearman") for m in MODES},
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "correlations.csv", index=False)


if __name__ == "__main__":
    run()
