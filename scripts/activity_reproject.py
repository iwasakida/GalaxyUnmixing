"""Re-observe each chosen TNG analog with its final counterpart's exact mask and PSF."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from activity_fetch import OUT, ROOT, plan
from activity_match import features, interval, weights
from activity_mock import run
from grad_manga import simulate


def project(job):
    i, t = job
    results = run({**t, **i, "reuse": False})
    density = [r for r in simulate((i, [t] * 3)) if r["noise"] == "floor"]
    for a, b in zip(results, density, strict=True):
        assert a["view"] == b["view"]
        a["density_contrast"] = b["density_contrast"]
    return results


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    selected = pd.read_csv(OUT / "assignments.csv").query(
        "case=='main' and stage=='both'"
    )
    targets = {r["plateifu"]: r for r in plan()}
    src = {r["sid"]: r for r in g[["sid", "source", "logM"]].to_dict("records")}
    jobs = [(src[r.sid], targets[r.plateifu]) for r in selected.itertuples()]
    with ProcessPoolExecutor(4) as pool:
        df = pd.DataFrame([v for q in pool.map(project, jobs) for v in q])
    df.to_csv(OUT / "reproject_views.csv", index=False)
    df = (
        df.groupby("sid", as_index=False)
        .mean(numeric_only=True)
        .merge(g[["sid", "logM"]], on="sid")
    )
    df = features(df, "sfr30_").merge(selected, on="sid", validate="one_to_one")
    t = pd.read_csv(OUT / "real.csv").set_index("plateifu").loc[df.plateifu]
    df["keep"] = (
        df.active
        & ((df.rate - df.obs_rate).abs() <= 0.30)
        & ((df.frac - df.obs_frac).abs() <= 0.15)
        & ((df.density_contrast - t.density_contrast.to_numpy()).abs() <= 0.1)
    )
    prior = (
        pd.read_csv(ROOT / "results/common/pairs.csv")
        .set_index("plateifu")
        .loc[df.plateifu]
    )
    df["prior_gap"] = prior.gap_8p6_age.to_numpy()
    df["new_gap"] = df.age - df.obs_age
    df.to_csv(OUT / "reproject.csv", index=False)
    rows = []
    for name, d in [("all", df), ("pass", df[df.keep])]:
        w = weights(len(d), np.random.default_rng(1812)) / len(d)
        a = w @ d.prior_gap.to_numpy()
        b = w @ d.new_gap.to_numpy()
        for field, val in [("prior", a), ("both", b), ("shrink", abs(a) - abs(b))]:
            rows.append({"scope": name, "n": len(d), "field": field, **interval(val)})
    pd.DataFrame(rows).to_csv(OUT / "reproject_summary.csv", index=False)
