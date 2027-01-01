"""Estimate overlaps and effect contrasts with refit bootstrap. No causal interpretation."""

import numpy as np
import pandas as pd
from external_eval import bootstrap, interval
from reversal_data import DATA, OUT
from scipy.special import expit


def normalized_weights(x, y, count):
    # Batched logistic score equations. Class overlap weights approximately balance means.
    beta = np.zeros((len(count), x.shape[1]))
    penalty = np.diag([0.0] + [0.05] * (x.shape[1] - 1))
    for _ in range(100):
        p = expit(beta @ x.T)
        residual = (count * (y - p)) @ x - beta @ penalty
        if abs(residual).max() < 1e-8:
            break
        h = (x.T[None, :, :] * (count * p * (1 - p))[:, None, :]) @ x
        step = np.linalg.solve(h + penalty, residual[..., None])[..., 0]
        beta += step / np.maximum(1, abs(step).max(axis=1, keepdims=True))
    if abs(residual).max() >= 1e-6:
        raise RuntimeError((abs(residual).max(), x.shape, abs(beta).max(), x.dtype))
    w = count * np.where(y, 1 - p, p)
    return np.where(y, w / w[:, y].sum(1)[:, None], -w / w[:, ~y].sum(1)[:, None])


def study(q, label, tag, keys=("fitmean", "mastar_equal")):
    q = q.dropna(subset=[label, "ha_in", "ha_out"]).sort_values(label, ascending=False)
    y = q[label].values.astype(bool)
    a, b = bootstrap(y, np.random.default_rng(2202), 2000)
    counts = np.hstack([a * y.sum(), b * (~y).sum()])
    base = ["logM", "z", "psf_over_re", "ba"]
    morph = ["sersic"]
    sf = ["ha_in", "ha_out"]
    keys = list(keys)
    prev = None
    records = []
    for stage, fields in [
        ("raw", []),
        ("base", base),
        ("morph", base + morph),
        ("activity", base + sf),
        ("joint", base + morph + sf),
    ]:
        x = q[fields].to_numpy()
        x = np.column_stack([np.ones(len(y)), (x - x.mean(0)) / x.std(0)])
        vals = []
        for start in range(0, len(counts), 64):
            w = normalized_weights(x, y, counts[start : start + 64])
            if not start:
                first = w[0]
                err = abs(first @ x).max()
                assert err < 0.05
            vals.append(w @ (100 * q[keys].values))
        v = np.vstack(vals)
        v = np.column_stack([v, v[:, 0] - v[:, 1]])
        if stage == "raw":
            prev = v
        for j, k in enumerate([*keys, "model_difference"]):
            records.append(
                {
                    "sample": tag,
                    "stage": stage,
                    "field": k,
                    "pos": sum(y),
                    "neg": sum(~y),
                    "positive_ess": 1 / (first[y] @ first[y]),
                    "negative_ess": 1 / (first[~y] @ first[~y]),
                    "balance_error": err,
                    **interval(v[:, j]),
                    **{
                        "change_" + t: s
                        for t, s in interval(v[:, j] - prev[:, j]).items()
                    },
                }
            )
    return records


def run():
    d = pd.read_csv(DATA / "main.csv")
    d["agree"] = d.major_post.where(d.major_post == d.major_all)
    rec = []
    for label in ["major_post", "agree", "major_all", "any_all", "tidal"]:
        rec.extend(study(d, label, label))
        pd.DataFrame(rec).to_csv(OUT / "overlap.csv", index=False)
    q = d.dropna(subset=["major_post"]).copy()
    q["bin"] = pd.cut(q.sersic, [0, 2, 3, 4, 5, 10])
    q.groupby(["bin", "major_post"], observed=True).agg(
        n=("fitmean", "size"), fraction=("fitmean", "mean"), ha=("ha_in", "mean")
    ).to_csv(OUT / "strata.csv")


if __name__ == "__main__":
    run()
