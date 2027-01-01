"""Evaluation with paired host resampling. Equal weights per event, not per epoch pair."""

import numpy as np
from cap_maps import DATA, ERROR, FRONT, FWHM, GRID, OUT, read
from frontier_fit import bootstrap, report, save, scores
from frontier_limits import band
from scipy.special import logit, ndtr

NAMES = ["LR", "RF", "XGB", "CNN", "Flow"]


def cdf(p, m):
    loc, ls, sk = np.moveaxis(p[..., 4:].reshape(*p.shape[:-1], 4, 3), -1, 0)
    u = (logit(np.asarray(m)[..., None]) - loc) * np.exp(-ls.clip(-2, 2))
    return (p[..., :4] * ndtr(np.sinh(np.arcsinh(u) + 0.8 * np.tanh(sk)))).sum(-1)


def quantile(p, q):
    lo = np.zeros(p.shape[:-1])
    hi = lo + 1
    for _ in range(22):
        m = (lo + hi) / 2
        low = cdf(p, m) < q
        lo = np.where(low, m, lo)
        hi = np.where(low, hi, m)
    return (lo + hi) / 2


def load():
    lr = np.load(GRID / "oof.npz")["predictions"][:, :, 1].reshape(5, 5, 1, -1, 4)
    ratio = (
        np.load(GRID / "ratio.npz")["prob"][:, :, :, 2]
        .reshape(2, 5, 5, 1, -1)
        .transpose(1, 2, 3, 4, 0)
    )
    tree, cnn, flow = [
        np.load(DATA / f"{k}.npz")["pred"].astype(float)
        for k in ["tree", "cnn", "flow"]
    ]
    flow = flow[:, :, 0]
    q = np.stack([1 - cdf(flow, m) for m in [0.25, 0.5]], -1)
    p = np.concatenate(
        [
            np.concatenate([lr, ratio], -1),
            tree,
            cnn,
            np.concatenate([flow[..., :4], q], -1)[:, :, None],
        ],
        2,
    )
    return p.reshape(5, 5, 5, -1, 4, 3, 6), flow


def main():
    p, flow = load()
    rows = read(FRONT / "index.csv")
    split = read(FRONT / "split.csv")
    h = np.array([s["sid"] for s in split])
    fold = np.array([int(s["fold"]) for s in split])
    elapsed = np.array([float(r["elapsed"]) for r in rows]).reshape(-1, 4)
    mu = np.array([float(r["mu"]) for r in rows[::4]])
    snap = np.array([r["snap"] for r in rows]).reshape(-1, 4)
    w = bootstrap(h, np.random.default_rng(469))
    out = []
    paired = []
    delta = []
    for i, j in np.ndindex(5, 5):
        ref = scores(p[i, j, 0, ..., :4], elapsed)
        for k, name in enumerate(NAMES):
            vals = scores(p[i, j, k, ..., :4], elapsed)
            if k:
                delta.append(ref["mae"] - vals["mae"])
            for metric, x in vals.items():
                sign = -1 if metric in ["mae", "bits"] else 1
                for tag, v in [
                    (metric, x),
                    ("gain_" + metric, sign * (x - ref[metric])),
                ]:
                    val, lo, hi = report(w, v)
                    out.append(
                        {
                            "fwhm": FWHM[i],
                            "error": ERROR[j],
                            "model": name,
                            "metric": tag,
                            "value": val,
                            "lo": lo,
                            "hi": hi,
                        }
                    )
            for col, cut in enumerate([0.25, 0.5]):
                pos = mu >= cut
                # Flow estimates the natural posterior. Convert to equal prior decisions using training prevalence.
                threshold = (
                    np.array([pos[fold != f].mean() for f in fold])[:, None, None]
                    if name == "Flow"
                    else 0.5
                )
                hit = (p[i, j, k, ..., 4 + col] >= threshold) == pos[:, None, None]
                weights = np.vstack([np.ones(len(h)), w])
                ba = (
                    sum(
                        (weights[:, g] @ hit[g].mean(-1))
                        / weights[:, g].sum(1, keepdims=True)
                        for g in (pos, ~pos)
                    )
                    / 2
                )
                for t, vec in zip(["0", "1", "2", "4", "all"], [*ba.T, ba.mean(1)]):
                    lo, hi = np.percentile(vec[1:], [2.5, 97.5])
                    out.append(
                        {
                            "fwhm": FWHM[i],
                            "error": ERROR[j],
                            "model": name,
                            "metric": f"ba_{cut}_{t}",
                            "value": vec[0],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    b = band(np.array(delta).reshape(5, 5, 4, -1), w)
    save(OUT / "comparison.csv", out)
    save(
        OUT / "simultaneous.csv",
        [
            {
                "fwhm": FWHM[i],
                "error": ERROR[j],
                "model": NAMES[k + 1],
                "gain": b[i, j, k, 0],
                "lo": b[i, j, k, 1],
                "hi": b[i, j, k, 2],
            }
            for i, j, k in np.ndindex(5, 5, 4)
        ],
    )
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 3)]:
        a, d = np.where(
            (snap[:, i, None] == snap[None, :, j])
            & (h[:, None] != h[None, :])
            & (fold[:, None] == fold[None, :])
        )
        weight = w[:, a] * w[:, d]
        weight /= weight.sum(1, keepdims=True)
        for name, pred in zip(NAMES, p[1, 3]):
            odds = pred[..., i] / pred[..., j].clip(1e-12)
            diff = odds[a, i, :, None] - odds[d, j, None, :]
            v = ((diff > 0) + 0.5 * (diff == 0)).mean((1, 2))
            lo, hi = np.percentile(weight @ v, [2.5, 97.5])
            paired.append(
                {
                    "early": [0, 1, 2, 4][i],
                    "late": [0, 1, 2, 4][j],
                    "pairs": len(a),
                    "model": name,
                    "value": v.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
    save(OUT / "pairs.csv", paired)
    calib = []
    qs = np.array([0.05, 0.16, 0.5, 0.84, 0.95])
    prior = np.array([np.quantile(mu[fold != k], qs) for k in fold]).T[:, :, None]
    for i, j in np.ndindex(5, 5):
        f = flow[i, j].reshape(len(h), 12, 16)
        limits = np.stack([quantile(f, q) for q in qs])
        for name, q in [("Flow", limits), ("train_prior", prior)]:
            stats = {"mu_mae": abs(q[2] - mu[:, None])}
            for k, level in enumerate([90, 68]):
                stats[f"cover{level}"] = (q[k] <= mu[:, None]) & (
                    q[-1 - k] >= mu[:, None]
                )
                stats[f"width{level}"] = q[-1 - k] - q[k]
            for metric, x in stats.items():
                val, lo, hi = report(w, x.mean(1))
                calib.append(
                    {
                        "fwhm": FWHM[i],
                        "error": ERROR[j],
                        "model": name,
                        "metric": metric,
                        "value": val,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    save(OUT / "calibration.csv", calib)


if __name__ == "__main__":
    main()
