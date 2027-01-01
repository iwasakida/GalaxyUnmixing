"""One-to-one comparisons at fixed mass and central concentration proxy."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from spec_compare import interval, weights
from spec_forward import DATA, DEST, OUT, ROOT


def run():
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv").set_index("sid")
    p = (
        pd.read_csv(DATA / "projected.csv")
        .query("noise=='floor'")
        .groupby("sid")
        .mean(numeric_only=True)
        .loc[g.index]
    )
    f = pd.read_csv(DEST / "forward.csv")
    o = pd.read_csv(OUT / "radial_catalog.csv")
    dm = g.logM.to_numpy()[:, None] - o.log_mstar.to_numpy()
    dc = p.density_contrast.to_numpy()[:, None] - o.density_contrast.to_numpy()
    rows = []
    for name, scale in [("mass", None), ("mass_density", 0.05)]:
        cost = (dm / 0.05) ** 2
        good = abs(dm) <= 0.05
        if scale:
            cost += (dc / scale) ** 2
            good &= abs(dc) <= scale
        i, j = linear_sum_assignment(np.where(good, cost, 1e5))
        i, j = i[good[i, j]], j[good[i, j]]
        pairs = pd.DataFrame(
            {
                "sid": g.index[i],
                "plateifu": o.plateifu.to_numpy()[j],
                "dm": dm[i, j],
                "dc": dc[i, j],
            }
        )
        assert pairs.sid.is_unique and pairs.plateifu.is_unique
        pairs.to_csv(DEST / (name + "_pairs.csv"), index=False)
        w = weights(len(i), np.random.default_rng(1603))
        for mode in ["direct", "grid", "clean", "sn50", "sn20"]:
            x = f[f["mode"] == mode].groupby("sid").mean(numeric_only=True).loc[g.index]
            for k in ["age_contrast", "Z_contrast"]:
                delta = x[k].to_numpy()[i] - o[k].to_numpy()[j]
                rows.append(
                    {
                        "match": name,
                        "n": len(i),
                        "mode": mode,
                        "field": k,
                        **interval(w @ delta / len(i)),
                    }
                )
    pd.DataFrame(rows).to_csv(DEST / "matched.csv", index=False)
    z = pd.read_csv(DEST / "limits.csv").groupby("sid").mean(numeric_only=True)
    w = weights(len(z), np.random.default_rng(1604))
    rows = []
    for k in ["low", "high", "both", "cap40", "cap60"]:
        delta = z[k] - z.raw
        rows.append(
            {"field": k, "mean": z[k].mean(), **interval(w @ delta.to_numpy() / len(z))}
        )
    pd.DataFrame(rows).to_csv(DEST / "limit_effects.csv", index=False)


if __name__ == "__main__":
    run()
