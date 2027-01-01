"""Frozen Step 16 model and same-target tests on the main Step 18 matches."""

import numpy as np
import pandas as pd
from activity_match import OUT, ROOT, assign, interval, sample, weights
from activity_transfer import auc, paired_domain, transform
from scipy.sparse.csgraph import connected_components


def main():
    x, z = sample(views=True)
    hosts = x.iloc[::3].reset_index(drop=True)
    a = pd.read_csv(OUT / "assignments.csv").query("case=='main'")
    ids = a.pivot(index="plateifu", columns="stage", values="sid").loc[
        a.loc[a.stage == "both", "plateifu"]
    ]
    t = z.set_index("plateifu").loc[ids.index]
    q = (
        pd.read_csv(ROOT / "results/spectra/ranks.csv")
        .set_index("plateifu")
        .loc[ids.index]
    )
    q.to_csv(OUT / "frozen_ranks.csv")
    old = pd.read_csv(ROOT / "results/spectra/oof.csv")
    labels = hosts.set_index("sid").loc[ids.both].mu2.to_numpy() >= 0.25
    w = weights(len(ids), np.random.default_rng(1810))
    w = w[(w[:, labels].sum(1) > 0) & (w[:, ~labels].sum(1) > 0)]
    rows = []
    for (mode, model), d in old[old["mode"].isin(["sn20", "sn50"])].groupby(
        ["mode", "model"]
    ):
        p = d.pivot(index="sid", columns="view", values="pred").loc[ids.both].to_numpy()
        rows.append({"mode": mode, "model": model, **interval(auc(labels, p, w))})
    pd.DataFrame(rows).to_csv(OUT / "frozen.csv", index=False)
    stages = []
    index = hosts.reset_index().set_index("sid")["index"]
    for stage in ["prior", "structure", "level", "both"]:
        ix = index.loc[ids[stage]].to_numpy()
        r = x.iloc[(ix[:, None] * 3 + np.arange(3)).ravel()]
        for mode in ["base", "augmented"]:
            left, right = transform(r, t, mode)
            scores = paired_domain(left, right)
            stages.append({"stage": stage, "mode": mode, "auc": np.mean(scores)})
    pd.DataFrame(stages).to_csv(OUT / "stage_domain.csv", index=False)
    # Conservative dependence check for shifts when two assignments reuse controls.
    checks = []
    x, z = sample()
    h = x.set_index("sid")
    for stage in ["prior", "structure", "level"]:
        edges = ids[stage].to_numpy()[:, None] == ids.both.to_numpy()[None, :]
        n, group = connected_components(edges, directed=False)
        w = weights(n, np.random.default_rng(1811))[:, group]
        for f in ["age", "light", "dn"]:
            oldgap = h.loc[ids[stage], f].to_numpy() - t[f].to_numpy()
            newgap = h.loc[ids.both, f].to_numpy() - t[f].to_numpy()
            reduction = (abs(w @ oldgap) - abs(w @ newgap)) / w.sum(1)
            checks.append(
                {"base": stage, "field": f, "components": n, **interval(reduction)}
            )
    pd.DataFrame(checks).to_csv(OUT / "clustered.csv", index=False)
    # Below the activity threshold only structure and activity class can be controlled.
    passive = z[z.quality & ~z.active]
    pool = x[~x.active]
    dist = (
        passive[["logM", "density_contrast"]].to_numpy()[:, None, :]
        - pool[["logM", "density_contrast"]].to_numpy()[None, :, :]
    ) / 0.1
    i, j = assign(np.where((abs(dist) <= 1).all(2), (dist**2).sum(2), 1e6))
    weak = passive.iloc[i]
    before = h.loc[weak.sid].age.to_numpy() - weak.age.to_numpy()
    after = pool.iloc[j].age.to_numpy() - weak.age.to_numpy()
    pd.DataFrame(
        {
            "plateifu": weak.plateifu,
            "sid": pool.iloc[j].sid.to_numpy(),
            "before": before,
            "after": after,
        }
    ).to_csv(OUT / "weak.csv", index=False)
    print("weak", len(i), before.mean(), after.mean())
    print("frozen", len(q), q.supported.sum(), q.selected.sum())


if __name__ == "__main__":
    main()
