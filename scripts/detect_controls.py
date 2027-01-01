"""Paired tests, spatial feature blocks and out-of-simulation strata."""

import numpy as np
import pandas as pd
from detect_fit import DATA, OUT, auc, fit, interval, read, save
from scipy.optimize import linear_sum_assignment


def pairs(x, y, negative, fold):
    i, j = np.flatnonzero(y), np.flatnonzero(negative)
    dx = abs(x[i, None] - x[None, j])
    cost = np.linalg.norm(dx, axis=2)
    cost[(dx.max(2) > 0.1) | (fold[i, None] != fold[None, j])] = 1e4
    a, b = linear_sum_assignment(cost)
    good = cost[a, b] < 1
    return i[a[good]], j[b[good]]


def controls():
    rows = read(OUT / "galaxies.csv")
    b = np.array([[float(r["logM"]), float(r["logR"])] for r in rows])
    quiet = np.array([float(r["any4"]) < 0.1 for r in rows])
    z = np.load(DATA / "features.npz")["x"][:, :, 1, 3].reshape(-1, 5, 7)
    checks = []
    matches = []
    blocks = []
    for model in ["LR", "XGB"]:
        p = dict(np.load(DATA / f"{model}_mu2.npz"))
        y = p["y"]
        fold = p["fold"]
        w = np.random.default_rng(471).multinomial(
            len(y), np.full(len(y), 1 / len(y)), size=3000
        )
        w = np.vstack([np.ones(len(y)), w])
        for name, j in [("means_grad", 2), ("no_harmonics", 4)]:
            p[name] = fit(
                np.c_[np.repeat(b, 3, 0), z[:, :, :j].reshape(len(z), -1)],
                np.repeat(y, 3),
                np.repeat(fold, 3),
                model,
            )
        prev = None
        for name in ["means", "means_grad", "no_harmonics", "31"]:
            val = auc(y, p[name], w)
            blocks.append(
                {"model": model, "features": name, "metric": "auc", **interval(val)}
            )
            if prev is not None:
                blocks.append(
                    {
                        "model": model,
                        "features": name,
                        "metric": "gain",
                        **interval(val - prev),
                    }
                )
            prev = val
        for label, neg in [("all", ~y), ("quiet4", quiet)]:
            i, j = pairs(b, y, neg, fold)
            assert (
                not (set(i) & set(j))
                and len(set(j)) == len(j)
                and (fold[i] == fold[j]).all()
            )
            if model == "LR":
                for a, d in zip(i, j):
                    matches.append(
                        {
                            "controls": label,
                            "sid_pos": rows[a]["sid"],
                            "sid_neg": rows[d]["sid"],
                            "fold": fold[a],
                            "delta_logM": b[a, 0] - b[d, 0],
                            "delta_logR": b[a, 1] - b[d, 1],
                        }
                    )
            draws = np.random.default_rng(471).integers(0, len(i), (3000, len(i)))
            values = {}
            for name in ["0", "means", "31"]:
                diff = p[name][i, :, None] - p[name][j, None, :]
                values[name] = ((diff > 0) + 0.5 * (diff == 0)).mean((1, 2))
            values["gain"] = values["31"] - values["means"]
            for name, x in values.items():
                checks.append(
                    {
                        "model": model,
                        "controls": label,
                        "input": name,
                        "pairs": len(i),
                        "pool": neg.sum(),
                        **interval(np.r_[x.mean(), x[draws].mean(1)]),
                    }
                )
    save(OUT / "matched.csv", checks)
    save(OUT / "pairs.csv", matches)
    save(OUT / "blocks.csv", blocks)


def conditional():
    d = pd.read_csv(DATA / "external_predictions.csv")
    d = d[d.split != "val"]
    res = []
    for name, s in d.groupby("simulation"):
        pos = s.major2.to_numpy() == 1
        x = s.log_mstar.to_numpy()
        c = s.is_central.to_numpy()
        i, j = np.where(
            pos[:, None]
            & ~pos[None, :]
            & (c[:, None] == c[None, :])
            & (abs(x[:, None] - x[None, :]) <= 0.1)
        )
        for model in ["LR", "XGB"]:
            for fields in ["mass_size", "all"]:
                p = s[f"major2_{model}_{fields}"].to_numpy()
                diff = p[i] - p[j]
                vals = (
                    pd.Series((diff > 0) + 0.5 * (diff == 0), index=i)
                    .groupby(level=0)
                    .mean()
                )
                res.append(
                    {
                        "sim": name,
                        "model": model,
                        "input": fields,
                        "positive_with_controls": len(vals),
                        "pairs": len(i),
                        "conditional_rank": vals.mean(),
                    }
                )
    save(OUT / "strata.csv", res)


if __name__ == "__main__":
    controls()
    conditional()
