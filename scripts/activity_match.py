"""Nested matches at fixed real targets; paired changes and balance diagnostics."""

import numpy as np
import pandas as pd
from activity_fetch import OUT, ROOT
from scipy.optimize import linear_sum_assignment
from spec_compare import interval, weights


def features(q, prefix):
    q = q.copy()
    inner, outer = q[prefix + "0"], q[prefix + "1"]
    total = inner + outer
    q["rate"] = np.log10(total.clip(lower=1e-15)) - q.logM
    q["active"] = q.rate >= -11.5
    q["frac"] = outer / total.replace(0, np.nan)
    q["level"] = q.rate.clip(lower=-11.5)
    q["radial"] = np.where(q.active, q.frac - 0.5, 0)
    return q


def sample(obs="ha", time=30, views=False):
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    x = pd.read_csv(OUT / "mock.csv")
    if not views:
        x = x.groupby("sid", sort=False, as_index=False).mean(numeric_only=True)
    x = x.merge(g[["sid", "logM", "mu2", "fof"]], on="sid", validate="many_to_one")
    z = pd.read_csv(OUT / "real.csv")
    z["quality"] = (z[["cov0", "cov1"]].min(axis=1) >= 0.8) & ((z.dap & (1 << 30)) == 0)
    return features(x, f"sfr{time}_"), features(z, obs)


def costs(x, z, cal):
    terms = []
    for key, scale in zip(
        ["logM", "density_contrast", "rate", "frac"], [cal, cal, 0.3, 0.15]
    ):
        terms.append((z[key].to_numpy()[:, None] - x[key].to_numpy()[None, :]) / scale)
    ds = np.array(terms)
    possible = z.quality.to_numpy()[:, None] & z.active.to_numpy()[:, None]
    out = []
    for k in [2, 3, 4]:
        ok = possible & np.all(np.abs(ds[:k]) <= 1 + 1e-9, axis=0)
        if k > 2:
            ok &= x.active.to_numpy()[None, :]
        out.append(np.where(ok, (ds[:k] ** 2).sum(0), 1e6))
    return out


def assign(cost):
    i, j = linear_sum_assignment(cost)
    keep = cost[i, j] < 1e6
    return i[keep], j[keep]


def process(name, x, z, cal):
    mats = costs(x, z, cal)
    i, _ = assign(mats[2])
    n = len(i)
    meta = {
        "case": name,
        "n": n,
        "real_valid": int(z.quality.sum()),
        "real_active": int((z.quality & z.active).sum()),
        "sim_active": int(x.active.sum()),
    }
    for label, c in zip(["structure", "level", "both"], mats):
        meta[label + "_possible"] = int((c < 1e6).any(1).sum())
        meta[label + "_unique"] = len(assign(c)[0])
    if not n:
        return meta, [], [], []
    target = z.iloc[i].reset_index(drop=True)
    before = x.reset_index().set_index("sid").loc[target.sid, "index"].to_numpy()
    stages = {"prior": before}
    for label, cost in zip(["structure", "level", "both"], mats):
        ii, jj = assign(cost[i])
        assert np.array_equal(ii, np.arange(n))
        stages[label] = jj
    w = weights(n, np.random.default_rng(1802)) / n
    rows = []
    balances = []
    pairs = []
    scores = {}
    for label, ids in stages.items():
        ref = x.iloc[ids].reset_index(drop=True)
        assert ref.sid.is_unique
        for k in ["logM", "density_contrast", "level", "frac", "radial"]:
            delta = ref[k] - target[k]
            if k == "frac":
                delta = delta[ref.active]
            balances.append(
                {
                    "case": name,
                    "stage": label,
                    "field": k,
                    "n_valid": delta.count(),
                    "mean": delta.mean(),
                    "mae": delta.abs().mean(),
                    "maximum": delta.abs().max(),
                }
            )
        for key in ["age", "light", "dn"]:
            val = w @ (ref[key] - target[key]).to_numpy()
            scores[label, key] = val
            rows.append(
                {
                    "case": name,
                    "n": n,
                    "stage": label,
                    "field": key,
                    "sim": ref[key].mean(),
                    "real": target[key].mean(),
                    **interval(val),
                }
            )
        for l, r in enumerate(ref.itertuples()):
            pairs.append(
                {
                    "case": name,
                    "stage": label,
                    "plateifu": target.plateifu[l],
                    "sid": r.sid,
                    "sim_rate": r.rate,
                    "obs_rate": target.rate[l],
                    "sim_frac": r.frac,
                    "obs_frac": target.frac[l],
                    "sim_age": r.age,
                    "obs_age": target.age[l],
                }
            )
    for k in ["age", "light", "dn"]:
        for base in ["prior", "structure", "level"]:
            a, b = scores[base, k], scores["both", k]
            for label, stat in [("change_", b - a), ("shrink_", np.abs(a) - np.abs(b))]:
                rows.append(
                    {
                        "case": name,
                        "n": n,
                        "stage": label + base,
                        "field": k,
                        **interval(stat),
                    }
                )
    return meta, rows, balances, pairs


def main():
    meta = []
    rows = []
    bal = []
    pairs = []
    for name, obs, time, cal in [
        ("main", "ha", 30, 0.1),
        ("tight", "ha", 30, 0.05),
        ("10Myr", "ha", 10, 0.1),
        ("100Myr", "ha", 100, 0.1),
        ("bpt", "strict", 30, 0.1),
        ("no_dust", "raw", 30, 0.1),
        ("ew_only", "ew", 30, 0.1),
        ("clean", "ha", 30, 0.1),
    ]:
        x, z = sample(obs, time)
        if name == "clean":
            z.quality &= (z.dap == 0) & (z.drp == 0)
        m, s, b, p = process(name, x, z, cal)
        meta.append(m)
        rows += s
        bal += b
        pairs += p
    for f, a in [
        ("coverage", meta),
        ("matched", rows),
        ("balance", bal),
        ("assignments", pairs),
    ]:
        pd.DataFrame(a).to_csv(OUT / (f + ".csv"), index=False)
    print(pd.DataFrame(meta).to_string(index=False))
    print(
        pd.DataFrame(rows)
        .query("case=='main' and field=='age'")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
