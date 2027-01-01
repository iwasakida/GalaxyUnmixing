"""Validate raw-map summaries, frozen labels, host splits and all reported matches."""

import numpy as np
import pandas as pd
from activity_fetch import OUT, ROOT, plan
from activity_match import sample
from activity_obs import measure
from sklearn.metrics import roc_auc_score


def main():
    x, z = sample()
    assert len(x) == x.fof.nunique() == x.sid.nunique() == 420
    assert len(z) == z.plateifu.nunique() == z.mangaid.nunique() == 162
    measured = pd.DataFrame([measure(r) for r in plan()])
    pd.testing.assert_frame_equal(
        measured, z[measured.columns], check_dtype=False, rtol=1e-7, atol=1e-8
    )
    prior = pd.read_csv(ROOT / "results/common/pairs.csv")
    for key in ["age", "Z", "light", "dn"]:
        np.testing.assert_allclose(
            x.set_index("sid").loc[prior.sid, key], prior["mock8p6_" + key], atol=1e-7
        )
    q = pd.read_csv(OUT / "assignments.csv")
    for _, d in q.groupby("case"):
        for _, part in d.groupby("stage"):
            assert (
                part.sid.is_unique
                and part.plateifu.is_unique
                and set(part.plateifu) == set(d.plateifu)
            )
    b = q.query("case=='main' and stage=='both'")
    left = x.set_index("sid").loc[b.sid].reset_index()
    right = z.set_index("plateifu").loc[b.plateifu].reset_index()
    assert (left.active & right.active & right.quality).all()
    for k, t in [
        ("rate", 0.3),
        ("frac", 0.15),
        ("density_contrast", 0.1),
        ("logM", 0.1),
    ]:
        assert abs(left[k] - right[k]).max() <= t + 1e-10
    scores = pd.read_csv(OUT / "oof.csv")
    stats = pd.read_csv(OUT / "detection.csv")
    for r in stats.itertuples():
        s = scores[(scores["mode"] == r.mode) & (scores.model == r.model)]
        assert len(s) == 1260 and not s.duplicated(["sid", "view"]).any()
        g = {"all": x, "active": x[x.active], "matched": left}[r.subset]
        v = s.merge(g[["sid", "mu2"]], on="sid")
        assert len(v) == 3 * r.n
        np.testing.assert_allclose(
            roc_auc_score(v.mu2 >= 0.25, v.pred), r.value, atol=1e-7
        )
    c = pd.read_csv(OUT / "catalog.csv").query("matched")
    assert set(c.plateifu) == set(b.plateifu)
    print(
        "PASS",
        len(z),
        "observations",
        len(b),
        "pairs",
        len(stats),
        "AUCs",
        c.within.sum(),
        "supported",
        c.priority.sum(),
        "candidates",
    )


if __name__ == "__main__":
    main()
