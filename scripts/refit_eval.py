"""Audit labels and spectral estimators on paired rows. All predictions face forward."""

import numpy as np
import pandas as pd
from grad_rank import model
from history_fit import library, window
from labelswap_eval import interval
from refit_fetch import DATA, OUT, ROOT, plan
from scipy.optimize import linear_sum_assignment


def observed():
    t = plan().merge(
        pd.read_csv(ROOT / "results/labelswap/real.csv")[["plateifu", "median"]],
        on="plateifu",
        validate="1:1",
    )
    ages = window(10 ** library()[0])
    rows = []
    for pid in t.plateifu:
        with np.load(DATA / f"fit_{pid}.npz") as f, np.load(DATA / f"{pid}.npz") as raw:
            vals = f["weights"][:, ages].sum(1)
            rows.append(
                {
                    "p0": vals[0],
                    "p1": vals[1],
                    "n0": f["counts"][0],
                    "n1": f["counts"][1],
                    "url": str(raw["url"]),
                    "sha256": str(raw["sha256"]),
                    "nbytes": int(raw["nbytes"]),
                }
            )
    t = pd.concat([t.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    t["sid"] = t.plateifu
    t["ppxf"] = (t.p0 + t.p1) / 2
    t["gradient"] = t.p0 - t.p1
    t["ffgrad"] = t["in"] - t.out
    t["quality"] = t[["n0", "n1"]].min(axis=1) >= 800
    assert t.ppxf.notna().equals(t.quality)
    return t


def simulated():
    t = (
        pd.read_csv(ROOT / "results/scene/projections.csv")
        .query("case=='both'")
        .sort_values(["sid", "view"])
        .reset_index(drop=True)
    )
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    with np.load(ROOT / "data/detection/LR_mu2.npz") as f:
        assert np.array_equal(f["y"], g.mu2 >= 0.25)
        g["fold"] = f["fold"]
    t = t.merge(g[["sid", "fold", "mu1", "fof"]], on="sid", validate="m:1")
    assert (
        t.fof.nunique() == 420
        and len(t) == 1260
        and (t.view.values == np.tile(np.arange(3), 420)).all()
    )
    rows = []
    for sid in t.sid.unique():
        with np.load(ROOT / f"data/scene/spectral/fit_{sid}.npz") as f:
            rows.extend(f["mock"][..., window(f["ages"])].sum(-1))
    t[["p0", "p1"]] = np.array(rows)
    t["ppxf"] = t.screen
    t["gradient"] = t.p0 - t.p1
    np.testing.assert_allclose((t.p0 + t.p1) / 2, t.ppxf)
    t["tree"] = (t.mu2 >= 0.25).astype(int)
    t["short"] = (t.mu1 >= 0.25).astype(int)
    return t


def predict(t, obs=None):
    x = t[["ppxf", "gradient"]].values
    t["score"] = np.nan
    for k in range(5):
        tr = t.fold != k
        assert not set(t.fof[tr]) & set(t.fof[~tr])
        est = model("XGB").fit(x[tr], t.tree[tr])
        t.loc[~tr, "score"] = est.predict_proba(x[~tr])[:, 1]
    if obs is not None:
        ok = obs.quality
        obs.loc[ok, "score"] = (
            model("XGB")
            .fit(x, t.tree)
            .predict_proba(obs.loc[ok, ["ppxf", "gradient"]].values)[:, 1]
        )


def weights(t, seed, equal=False):
    ids, ix, counts = np.unique(t.sid, return_inverse=True, return_counts=True)
    n = len(ids)
    w = np.vstack(
        [np.ones(n), np.random.default_rng(seed).multinomial(n, np.ones(n) / n, 4000)]
    )[:, ix]
    return w / counts[ix] if equal else w


def measures(x, y, w):
    y = np.asarray(y, bool)
    x = np.asarray(x)
    assert np.isfinite(x).all()
    a = x[y]
    b = x[~y]
    u = w[:, y]
    v = w[:, ~y]
    p = u @ a / u.sum(1)
    q = v @ b / v.sum(1)
    c = (a[:, None] > b) + 0.5 * (a[:, None] == b)
    auc = ((u @ c) * v).sum(1) / (u.sum(1) * v.sum(1))
    return (p - q) * 100, auc, p * 100, q * 100


def evaluate(sim, real=None):
    rows = []

    def record(group, label, field, t, v, y):
        rows.append(
            dict(
                group=group,
                label=label,
                field=field,
                hosts=t.sid.nunique(),
                pos=int(y.sum()),
                neg=int(len(y) - y.sum()),
                **{
                    prefix + k: z
                    for prefix, s in zip(["", "auc_", "posmean_", "negmean_"], v)
                    for k, z in interval(s).items()
                },
            )
        )

    for name, sub in [
        ("full", sim),
        ("selected", sim.dropna(subset=["image"])),
        ("equal", sim.dropna(subset=["image"])),
    ]:
        w = weights(sub, 2601, name == "equal")
        for score in ["ppxf", "score", "particle"]:
            orig = measures(sub[score], sub.tree, w)
            record(name, "tree", score, sub, orig, sub.tree)
            if name == "full":
                continue
            for key in ["image", "short"]:
                a = measures(sub[score], sub[key], w)
                record(name, key, score, sub, a, sub[key])
                if key == "image":
                    record(
                        name,
                        "image-tree",
                        score,
                        sub,
                        [i - j for i, j in zip(a, orig)],
                        sub.image,
                    )
        if name != "full":
            mix = measures(sub.tree, sub.image, w)
            record(name, "image", "tree_rate", sub, mix, sub.image)
            naive = mix[0] * measures(sub.ppxf, sub.tree, w)[0] / 100
            rows.append(
                dict(group=name, label="image", field="mix_only", **interval(naive))
            )
            rows.append(
                dict(
                    group=name,
                    label="image",
                    field="residual",
                    **interval(measures(sub.ppxf, sub.image, w)[0] - naive),
                )
            )
    if real is None:
        return pd.DataFrame(rows)
    for key in ["major_post", "median"]:
        tot = real.dropna(subset=[key])
        for name, t in [("original", tot), ("paired", tot[tot.quality])]:
            w = weights(t, 2502)
            y = t[key]
            ff = measures(t.fixed, y, w)
            record(name, key, "fixed", t, ff, y)
            if name == "original":
                continue
            for field in [
                "ppxf",
                "p0",
                "p1",
                "gradient",
                "in",
                "out",
                "ffgrad",
                "score",
            ]:
                a = measures(t[field], y, w)
                record(name, key, field, t, a, y)
                if field == "ppxf":
                    record(
                        name, key, "ppxf-fixed", t, [i - j for i, j in zip(a, ff)], y
                    )
        a = t[t[key] == 1]
        b = t[t[key] == 0]

        def coord(z):
            return z[["logM", "z"]].values / [0.1, 0.01]

        d = abs(coord(a)[:, None, :] - coord(b)[None, :, :])
        i, j = linear_sum_assignment(np.where(d.max(2) <= 1, (d**2).sum(2), 1e5))
        ok = d[i, j].max(1) <= 1
        l = a.iloc[i[ok]]
        r = b.iloc[j[ok]]
        pairs = pd.DataFrame({"left": l.sid.values, "right": r.sid.values})
        pairs.to_csv(OUT / f"pairs_{key}.csv", index=False)
        z = pd.concat([l, r])
        w = weights(l, 2503)
        w = np.hstack([w, w])
        for k in ["ppxf", "fixed", "score"]:
            record("matched", key, k, z, measures(z[k], z[key], w), z[key])
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    sim = simulated()
    real = observed()
    predict(sim, real)
    evaluate(sim, real).to_csv(OUT / "summary.csv", index=False)
    sim.to_csv(OUT / "sim.csv", index=False)
    real.to_csv(OUT / "observed.csv", index=False)
