"""Inject a simple foreground screen without changing stellar populations."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from common_fetch import RES, SAVE, plan
from common_fit import GOOD, W, dn, fit, mock, vac_to_air
from spec_compare import interval, weights


def screen(spectrum, av):
    result = spectrum * 10 ** (-0.4 * av * (W / 5500.0) ** (-0.7))
    return result / np.median(result)


def run(r):
    pid = r["plateifu"]
    dest = RES / ("dust_" + pid.replace("-", "_") + ".csv")
    if dest.exists():
        return
    with np.load(SAVE / (pid + ".npz")) as obs:
        wave = vac_to_air(obs["wave"] / (1 + r["z"]))
        real = np.array([np.interp(W, wave, x) for x in obs["flux"]])
        mask = np.array([np.interp(W, wave, c) > 0.98 for c in obs["coverage"]])
        attenuation = obs["pipe"][:, 3]
    sims = mock(r)
    out = []
    for k in range(2):
        good = mask[k] & GOOD & np.isfinite(real[k]) & (real[k] > 0)
        y = real[k] / np.median(real[k, good])
        noise = np.median(abs(np.diff(y, 2)[good[1:-1]])) / 0.67449 / np.sqrt(6)
        rng = np.random.default_rng([1702, r["sid"], k])
        for v, rings in enumerate(sims):
            flux = screen(rings[k][0], attenuation[k]) + noise * rng.normal(size=len(W))
            for deg in [0, 6]:
                age, z, light, _, _, _, status = fit(flux, good, deg)
                out.append(
                    {
                        "plateifu": pid,
                        "ring": k,
                        "view": v,
                        "degree": deg,
                        "age": age,
                        "Z": z,
                        "light": light,
                        "dn": dn(flux),
                        "status": status,
                    }
                )
    pd.DataFrame(out).to_csv(dest, index=False)


def summary():
    d = pd.read_csv(RES / "pairs.csv").set_index("plateifu")
    rows = []
    for pid, r in d.iterrows():
        q = pd.read_csv(RES / ("dust_" + pid.replace("-", "_") + ".csv"))
        assert len(q) == 12 and (q.status > 0).all()
        g = q.groupby(["degree", "ring"])[["age", "light", "dn", "Z"]].mean()
        row = {"plateifu": pid}
        for deg in [0, 6]:
            for k, v in (g.loc[deg, 0] - g.loc[deg, 1]).items():
                row[f"shift{deg}_{k}"] = v - r[f"mock8p{deg}_{k}"]
                row[f"gap{deg}_{k}"] = v - r[f"real8p{deg}_{k}"]
        rows.append(row)
    x = pd.DataFrame(rows).set_index("plateifu")
    x.to_csv(RES / "dust_pairs.csv")
    w = weights(len(x), np.random.default_rng(1703))
    pd.DataFrame(
        [{"field": k, **interval(w @ x[k].to_numpy() / len(x))} for k in x]
    ).to_csv(RES / "dust_summary.csv", index=False)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                run, [r for r in plan() if (RES / (r["plateifu"] + ".csv")).exists()]
            )
        )
    summary()
