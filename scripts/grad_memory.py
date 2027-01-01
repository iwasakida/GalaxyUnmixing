"""Central origin information half crossings, conditional on gas content."""

import numpy as np
import pandas as pd
from grad_fetch import OUT, ROOT, save
from memory_bits import FIELDS
from obs_summary import bootstrap


def crossing(curve, times):
    # right-censored if still above one half at last measurement
    hit = curve >= curve[:, [0]] * 0.5
    last = np.where(hit, np.arange(len(times)), -1).max(1)
    out = np.full(len(last), np.inf)
    good = (last >= 0) & (last < len(times) - 1)
    i = np.flatnonzero(good)
    j = last[i]
    u = (curve[i, j] - curve[i, 0] * 0.5) / (curve[i, j] - curve[i, j + 1])
    out[i] = times[j] + (times[j + 1] - times[j]) * u
    out[curve[:, 0] <= 0] = np.nan
    return out


def summarize(name, z, p):
    times = np.sort(z.time.unique())
    p = p.set_index("donor").loc[sorted(z.donor.unique())]
    data = (
        z.sort_values(["donor", "time"])[FIELDS]
        .to_numpy()
        .reshape(len(p), len(times), 5)
    )
    assert np.isfinite(data).all()
    ids = p.sid.to_numpy()
    w = bootstrap(ids, np.random.default_rng(474))
    w = np.vstack([np.ones(len(ids)), w])
    out = []
    raw = []
    for cut in [0.1, 0.2, 0.3]:
        wet = p.gas.to_numpy() >= cut
        for field, values in zip(FIELDS, data.transpose(2, 0, 1)):
            samples = []
            for label, g in [("wet", wet), ("dry", ~wet)]:
                mean = (w[:, g] @ values[g]) / w[:, g].sum(1, keepdims=True)
                samples.append(mean)
                t = crossing(mean, times)
                censored = np.mean(t[1:] > 4)
                for k, time in enumerate(times):
                    lo, hi = np.percentile(mean[1:, k], [2.5, 97.5])
                    raw.append(
                        {
                            "mode": name,
                            "cut": cut,
                            "group": label,
                            "field": field,
                            "time": time,
                            "mean": mean[0, k],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
                a, b = np.nanquantile(t[1:], [0.025, 0.975], method="inverted_cdf")
                out.append(
                    {
                        "mode": name,
                        "cut": cut,
                        "group": label,
                        "n": g.sum(),
                        "field": field,
                        "half": t[0],
                        "lo": a,
                        "hi": b,
                        "censored": censored,
                        "invalid": np.isnan(t[1:]).mean(),
                        "remaining4": mean[0, -1] / mean[0, 0],
                    }
                )
            diff = samples[0] - samples[1]
            for k, time in enumerate(times):
                lo, hi = np.percentile(diff[1:, k], [2.5, 97.5])
                raw.append(
                    {
                        "mode": name,
                        "cut": cut,
                        "group": "wet_minus_dry",
                        "field": field,
                        "time": time,
                        "mean": diff[0, k],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return out, raw


def main():
    p = pd.read_csv(OUT / "pre.csv", dtype={"donor": str})
    z = pd.read_csv(ROOT / "results/observing/events.csv", dtype={"donor": str}).query(
        "zone==0 and case=='mock'"
    )
    d = pd.read_csv(ROOT / "results/dynamics/radial.csv", dtype={"donor": str}).query(
        "cut==20 and zone==0 and target<=4"
    )
    d = d[d.donor.isin(z.donor)].rename(columns={"target": "time"})
    d[FIELDS] *= 1000
    assert d.donor.nunique() == z.donor.nunique() == 113
    half, series = zip(summarize("ideal", d, p), summarize("mock", z, p))
    save(OUT / "halftimes.csv", [r for block in half for r in block])
    save(OUT / "memory.csv", [r for block in series for r in block])


if __name__ == "__main__":
    main()
