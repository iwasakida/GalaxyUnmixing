"""Bootstrap the remaining discrepancy with independent draws in each domain."""

import numpy as np
import pandas as pd
from labelswap_eval import OUT, ROOT, interval, summary


def sample(q, key, ident, rng):
    z = q.dropna(subset=[key])
    host, idx = np.unique(z[ident], return_inverse=True)
    w = np.vstack(
        [
            np.ones(len(host)),
            rng.multinomial(len(host), np.ones(len(host)) / len(host), 4000),
        ]
    )

    def avg(mask):
        return (
            w
            @ np.bincount(
                idx, weights=z.fitmean.values * 100 * mask, minlength=len(host)
            )
        ) / (w @ np.bincount(idx, weights=mask.astype(float), minlength=len(host)))

    def means(y):
        a, b = avg(y), avg(~y)
        return {"positive": a, "negative": b, "gap": a - b}

    return means(z[key].values == 1), means(
        z.mu2.values >= 0.25
    ) if "mu2" in z else None


def run():
    pred = pd.read_csv(OUT / "predictions.csv")
    real = pd.read_csv(OUT / "real.csv")
    rng = np.random.default_rng(2311)
    rows = []
    checks = []
    other = []
    for key in ["fixed", "median"]:
        q = pred.query("case=='main' and good").copy()
        obs, _ = sample(real, key, "plateifu", rng)
        est, truth = sample(q, key, "sid", rng)
        for which, d in [
            ("tree", truth),
            ("image", est),
            ("observed", obs),
            ("swap", {k: est[k] - truth[k] for k in est}),
            ("remaining", {k: est[k] - obs[k] for k in est}),
        ]:
            for field, v in d.items():
                rows.append(
                    {"mode": key, "comparison": which, "field": field, **interval(v)}
                )
        for k, g in [("real", real), ("mock", q)]:
            y = (g.major_post if k == "real" else (g.mu2 >= 0.25).astype(float)).fillna(
                -1
            )
            for a, b in zip(y, g[key].fillna(-1)):
                checks.append({"sample": k, "mode": key, "reference": a, "image": b})
        v = pd.read_csv(ROOT / "data/adapt/mock.csv").query("psf==0.5")
        tmp = q.drop(columns=["fitmean"]).merge(
            v[["sid", "view", "fitmean"]], on=["sid", "view"], validate="1:1"
        )
        other.extend(summary(tmp, key, "individual_view", key))
        # Use only hosts with usable images in all three orientations.
        tmp = q[q.groupby("sid").sid.transform("size") == 3]
        other.extend(summary(tmp, key, "complete_views", key))
        # Projections in opposite classes still share a bootstrap draw.
        tmp = q[q[key].notna()].copy()
        tmp = (
            tmp.groupby("sid")
            .agg({"mu1": "first", "mu2": "first", "fitmean": "first", key: "mean"})
            .reset_index()
        )
        tmp = tmp[tmp[key].isin([0.0, 1.0])]
        other.extend(summary(tmp, key, "consistent_hosts", key))
    pd.DataFrame(rows).to_csv(OUT / "contrast.csv", index=False)
    pd.DataFrame(checks).value_counts().reset_index(name="n").to_csv(
        OUT / "confusion.csv", index=False
    )
    pd.DataFrame(other).to_csv(OUT / "checks.csv", index=False)


if __name__ == "__main__":
    run()
