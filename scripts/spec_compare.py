"""Paired host bootstrap for forward-modelling stages and OOF detection."""

import numpy as np
import pandas as pd
from grad_rank import StandardScaler, auc, drift, interval, model, overlap, rankdata
from spec_forward import DATA, DEST, OUT, ROOT


def weights(n, rng):
    return np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=3000)])


def run():
    rng = np.random.default_rng(1602)
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    o = pd.read_csv(OUT / "observed.csv").query("quality==1")
    f = pd.read_csv(DEST / "forward.csv")
    p = (
        pd.read_csv(DATA / "projected.csv")
        .query("noise=='floor'")
        .reset_index(drop=True)
    )
    y = (g.mu2 >= 0.25).to_numpy()
    fold = np.load(ROOT / "data/detection/LR_mu2.npz")["fold"]
    assert (
        np.array_equal(p.sid, np.repeat(g.sid, 3))
        and g.groupby("fof").apply(lambda a: len(set(fold[a.index])) == 1).all()
    )
    w = weights(len(g), rng)
    b = weights(len(o), rng)
    keys = ["density_contrast", "age_contrast", "Z_contrast"]
    z = o[keys].to_numpy()
    rows = []
    perf = []
    baseline = {}
    ref = {}
    predictions = []
    catalog = o[["plateifu"]].copy()
    for mode in ["floor", "direct", "grid", "clean", "sn50", "sn20"]:
        x = p[keys].to_numpy().copy()
        if mode != "floor":
            d = f[f["mode"] == mode].reset_index(drop=True)
            for k in ["sid", "view", "template"]:
                assert np.array_equal(p[k], d[k])
            x[:, 1:] = d[keys[1:]].to_numpy()
        host = x.reshape(-1, 3, 3).mean(1)
        for j, key in enumerate(keys[1:], 1):
            u = w @ host[:, j] / len(g)
            v = b @ z[:, j] / len(o)
            if mode == "floor":
                ref[key] = u
            for stat, val in [("gap", u - v), ("vs_floor", u - ref[key])]:
                rows.append(
                    {
                        "mode": mode,
                        "field": key,
                        "stat": stat,
                        "sim": u[0],
                        "observed": v[0],
                        **interval(val),
                    }
                )
        scaler = StandardScaler().fit(x)
        dist = overlap(scaler.transform(x), scaler.transform(z))
        catalog[mode + "_dist"] = dist
        domain = drift(x, z)
        for kind in ["LR", "XGB"]:
            pred = np.empty(len(x))
            for k in range(5):
                tr = np.repeat(fold != k, 3)
                s = StandardScaler().fit(x[tr])
                est = model(kind).fit(
                    s.transform(x[tr]), np.repeat(y, 3)[tr].astype(int)
                )
                pred[~tr] = est.predict_proba(s.transform(x[~tr]))[:, 1]
            predictions.append(
                p[["sid", "view"]].assign(mode=mode, model=kind, pred=pred)
            )
            a = auc(y, pred.reshape(-1, 3), w)
            if mode == "floor":
                baseline[kind] = a
            delta = interval(a - baseline[kind])
            perf.append(
                {
                    "mode": mode,
                    "model": kind,
                    "domain_auc": domain,
                    "support": (dist <= 1).sum(),
                    **interval(a),
                    **{"delta_" + k: v for k, v in delta.items()},
                }
            )
            scores = (
                model(kind)
                .fit(scaler.transform(x), np.repeat(y, 3).astype(int))
                .predict_proba(scaler.transform(z))[:, 1]
            )
            catalog[mode + "_" + kind] = 100 * (rankdata(scores) - 0.5) / len(o)
    catalog["supported"] = catalog[["sn20_dist", "sn50_dist"]].max(axis=1) <= 1
    catalog["selected"] = catalog.supported & (
        catalog[["sn20_LR", "sn20_XGB", "sn50_LR", "sn50_XGB"]].min(axis=1) >= 80
    )
    for name, frame in [
        ("contrasts", pd.DataFrame(rows)),
        ("metrics", pd.DataFrame(perf)),
        ("oof", pd.concat(predictions)),
        ("ranks", catalog),
    ]:
        frame.to_csv(DEST / (name + ".csv"), index=False)
    print(catalog[["supported", "selected"]].sum())


if __name__ == "__main__":
    run()
