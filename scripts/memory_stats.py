"""Galaxy-clustered inference and stratified summaries for origin information."""

import numpy as np
from memory_bits import FIELDS
from memory_events import OUT, read, save
from scipy.stats import t


def holm(p):
    idx = np.argsort(p)
    adj = np.empty(len(idx))
    adj[idx] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[idx] * np.arange(len(p), 0, -1))
    )
    return adj


def fit(x, y, g):
    ids, group = np.unique(g, return_inverse=True)
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    n, k = x.shape
    assert np.linalg.matrix_rank(x) == k
    u = np.zeros((len(ids), k))
    np.add.at(u, group, x * (y - x @ b)[:, None])
    a = u @ np.linalg.inv(x.T @ x)
    return b, a.T @ a * (n - 1) / (n - k) * len(ids) / (len(ids) - 1), len(ids) - 1


def slopes(rows, fields, variant="main"):
    def col(k):
        return np.array([float(r[k]) for r in rows])

    g = col("sid")
    time = col(variant if variant in ("lo", "hi") else "time") - 4
    ratio = np.log2(col("mu") / 0.5)
    x = np.c_[
        np.ones(len(rows)),
        time,
        ratio,
        time * ratio,
        col("logM") - 11,
        col("logR") - 0.6,
    ]
    if np.ptp(col("rank")) > 0:
        x = np.c_[x, col("rank") - 1]
    results = []
    for k in fields:
        y = col(k + "_raw" if variant == "raw" else k)
        b, cov, df = fit(x, y, g)
        for term, v in [
            ("time", np.eye(len(b))[1]),
            ("ratio", np.eye(len(b))[2]),
            ("interaction", np.eye(len(b))[3]),
        ] + [
            (f"time_at_{mu}", np.eye(len(b))[1] + np.log2(mu / 0.5) * np.eye(len(b))[3])
            for mu in (0.2, 0.35, 0.7)
        ]:
            effect = v @ b
            se = np.sqrt(v @ cov @ v)
            margin = t.ppf(0.975, df) * se
            results.append(
                {
                    "variant": variant,
                    "field": k,
                    "term": term,
                    "n": len(g),
                    "galaxies": df + 1,
                    "estimate": effect,
                    "low": effect - margin,
                    "high": effect + margin,
                    "p": 2 * t.sf(abs(effect / se), df),
                    "p_holm": "",
                }
            )
    if variant == "main":
        primary = [r for r in results if r["term"] in ("time", "ratio", "interaction")]
        for r, p in zip(primary, holm([r["p"] for r in primary])):
            r["p_holm"] = p
    return results


def bins(rows, fields):
    times = np.digitize([float(r["time"]) for r in rows], [2, 4, 6, 8])
    mu = np.array([float(r["mu"]) for r in rows])
    ratios = np.digitize(mu, [0.25, 0.5])
    values = np.array([[float(r[k]) for k in fields] for r in rows])
    g = np.array([r["sid"] for r in rows])
    rng = np.random.default_rng(46)
    summary = []
    for j in [-1, 0, 1, 2]:
        for i in [-1, 0, 1, 2, 3, 4]:
            use = ((i == -1) | (times == i)) & (
                (j == -1) | ((ratios == j) & np.isfinite(mu))
            )
            if not use.any():
                continue
            ids, ix, cnts = np.unique(g[use], return_inverse=True, return_counts=True)
            vals = values[use]
            sums = np.zeros((len(ids), len(fields)))
            np.add.at(sums, ix, vals)
            boot = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000)
            draws = boot @ sums / (boot @ cnts)[:, None]
            lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
            for k, name in enumerate(fields):
                summary.append(
                    {
                        "time_bin": i,
                        "ratio_bin": j,
                        "field": name,
                        "n": len(vals),
                        "galaxies": len(ids),
                        "two": sum(int(r["two"]) for r, u in zip(rows, use) if u),
                        "mean": vals[:, k].mean(),
                        "median": np.median(vals[:, k]),
                        "low": lo[k] if len(ids) > 1 else "",
                        "high": hi[k] if len(ids) > 1 else "",
                    }
                )
    return summary


if __name__ == "__main__":
    rows = read(OUT / "bits.csv")
    save(OUT / "bins.csv", bins(rows, FIELDS + ["radius_bits"]))
    valid = [r for r in rows if np.isfinite(float(r["mu"]))]
    results = []
    for variant, subset in [
        ("main", valid),
        ("first", [r for r in valid if r["rank"] == "1"]),
        ("ordered", [r for r in valid if float(r["secondary"]) <= float(r["primary"])]),
        ("lo", valid),
        ("hi", valid),
        ("raw", valid),
    ]:
        results += slopes(subset, FIELDS, variant)
    save(OUT / "slopes.csv", results)
