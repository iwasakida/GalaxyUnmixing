"""Exploratory agreement of global and stage labels and exact LR logit contributions."""

import numpy as np
import pandas as pd
from activity_transfer import BASE
from external_eval import (
    KINDS,
    MODES,
    OUT,
    ROOT,
    auc_draws,
    bootstrap,
    design,
    interval,
    model,
)
from scipy.special import expit


def run():
    p = ROOT / "results/history"
    x = pd.read_csv(p / "mock.csv")
    z = pd.read_csv(p / "real.csv").query("quality")
    cat = (
        pd.read_csv(OUT / "labels.csv")
        .merge(pd.read_csv(OUT / "scores.csv"), on="plateifu", validate="1:1")
        .set_index("plateifu")
        .loc[z.plateifu]
    )
    assert len(cat) == 158
    y = (x.mu2 >= 0.25).astype(int).values
    pos = cat.major_post.values == 1
    neg = cat.major_post.values == 0
    terms = []
    for mode in MODES:
        a, b = design(x, z, mode)
        est = model("LR").fit(a, y)
        v = b * est.coef_[0]
        np.testing.assert_allclose(
            expit(v.sum(1) + est.intercept_[0]), cat[mode + "_LR"]
        )
        keys = BASE + ["level", "radial", "fitmean", "fitgrad"]
        for j in range(b.shape[1]):
            terms.append(
                {
                    "mode": mode,
                    "feature": keys[j],
                    "coef": est.coef_[0, j],
                    "obs": v[pos, j].mean() - v[neg, j].mean(),
                    "sim": (a[y == 1, j].mean() - a[y == 0, j].mean())
                    * est.coef_[0, j],
                }
            )
    pd.DataFrame(terms).to_csv(OUT / "terms.csv", index=False)
    rows = []
    rng = np.random.default_rng(2002)
    for key in ["major_all", "any_all"]:
        q = cat[cat.major_post == cat[key]]
        target = q.major_post.values == 1
        w = bootstrap(target, rng)
        for kind in KINDS:
            base = auc_draws(target, q["augmented_" + kind].values, w)
            for mode in ["mean", "spatial"]:
                a = auc_draws(target, q[mode + "_" + kind].values, w)
                rows.append(
                    {
                        "confirm": key,
                        "model": kind,
                        "n": len(q),
                        "pos": target.sum(),
                        "mode": mode,
                        "baseline": base[0],
                        "auc": a[0],
                        **interval(a - base),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "agreement.csv", index=False)


if __name__ == "__main__":
    run()
