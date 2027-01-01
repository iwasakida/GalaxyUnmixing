"""Nested matched samples with fixed real targets and host-linked paired resampling."""

import numpy as np
import pandas as pd
from activity_match import assign, costs, sample, weights
from grad_rank import interval
from history_fetch import DATA, OUT, ROOT
from history_fit import jobs, window
from scipy.sparse.csgraph import connected_components


def firefly(r):
    with np.load(DATA / f"{r['plateifu']}.npz") as f:
        g = f["geo"]
        a, _, w = f["ssp"].reshape(-1, 8, 3).transpose(2, 0, 1)
    d = np.hypot(g[:, 1], g[:, 2]) * r["kpc_arcsec"]
    ok = (
        (g[:, 0] >= 0)
        & (w >= 0).all(1)
        & (abs(w.sum(1) - 1) < 1e-4)
        & np.isfinite(a).all(1)
    )
    val = (w * window(10 ** np.clip(a, -5, 3))).sum(1)
    return [
        val[m].mean() if m.sum() >= 3 else np.nan
        for m in (ok & (d < 2), ok & (d >= 2) & (d < 4))
    ]


def add(q, key, a):
    q[key + "0"], q[key + "1"] = a.T
    q[key + "mean"] = a.mean(1)
    q[key + "grad"] = a[:, 0] - a[:, 1]


def features():
    x, z = sample(views=True)
    obs = {}
    sim = []
    truth = []
    for i, r in enumerate(jobs()):
        with np.load(DATA / f"fit_{r['sid']}.npz") as f:
            assert (x.sid.iloc[3 * i : 3 * i + 3] == r["sid"]).all() and str(
                f["template"]
            ) == r["plateifu"]
            sel = window(f["ages"])
            for key in ["mock", "real"]:
                assert np.allclose(f[key].sum(-1), 1)
            sim.extend(f["mock"][..., sel].sum(-1))
            truth.extend(f["truth"])
            if r["original"]:
                obs[r["plateifu"]] = (f["real"][:, sel].sum(-1), firefly(r))
    for j, key in enumerate(["fit", "alt"]):
        add(z, key, np.array([obs[p][j] for p in z.plateifu]))
        add(x, key, np.array([sim, truth][j]))
    x.to_csv(OUT / "mock.csv", index=False)
    z.to_csv(OUT / "real.csv", index=False)
    host, _ = sample()
    h = x.groupby("sid", sort=False).mean(numeric_only=True)
    assert np.array_equal(host.sid, h.index)
    for k in h:
        if k.startswith(("fit", "alt")):
            host[k] = h[k].values
    checks = []
    for name, q in [("TNG", host), ("MaNGA", z)]:
        for v in ["0", "1", "mean", "grad"]:
            a, b = q["fit" + v], q["alt" + v]
            checks.append(
                {
                    "sample": name,
                    "field": v,
                    "n": b.count(),
                    "rho": a.corr(b, "spearman"),
                    "bias": (a - b).mean(),
                    "mae": (a - b).abs().mean(),
                    "fit": a.mean(),
                    "alt": b.mean(),
                }
            )
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
    return host, z


def cluster(ids):
    ids = np.array(ids)
    edge = np.any(ids[:, None, :, None] == ids[None, :, None, :], axis=(2, 3))
    n, group = connected_components(edge, directed=False)
    w = weights(n, np.random.default_rng(1901))[:, group]
    return w / w.sum(1)[:, None], n


def run():
    x, z = features()
    prev = pd.read_csv(ROOT / "results/activity/assignments.csv").query(
        "case=='main' and stage=='both'"
    )
    pairs = []
    stats = []
    balance = []
    for group in ["active", "wide"]:
        t = (
            z.set_index("plateifu").loc[prev.plateifu].reset_index()
            if group == "active"
            else z
        )
        old = prev.sid if group == "active" else z.sid
        prior = pd.Index(x.sid).get_indexer(old)
        assert min(prior) >= 0
        if group == "active":
            base = costs(x, t, 0.1)[2]
        else:
            ds = np.array(
                [
                    (t[k].values[:, None] - x[k].values) / 0.1
                    for k in ["density_contrast", "logM"]
                ]
            )
            base = np.where((abs(ds) <= 1 + 1e-9).all(0), (ds**2).sum(0), 1e6)
        for proxy in ["fit", "alt", "strict"]:
            tag = proxy
            if tag == "strict":
                proxy = "fit"
            for tol in [0.05, 0.025, 0.10]:
                meta = {"group": group, "proxy": tag, "tol": tol}
                d = np.array(
                    [
                        (t[proxy + k].values[:, None] - x[proxy + k].values) / tol
                        for k in ["mean", "0", "1"]
                    ]
                )
                mean = np.where(abs(d[0]) <= 1, base + d[0] ** 2, 1e6)
                full = np.where((abs(d) <= 1).all(0), base + (d[1:] ** 2).sum(0), 1e6)
                if tag == "strict":
                    full = np.where(abs(d[1] - d[2]) <= 1, full, 1e6)
                i, j = assign(full)
                if not len(i):
                    continue
                ii, jj = assign(mean[i])
                assert np.array_equal(ii, np.arange(len(i)))
                ref = t.iloc[i]
                stages = {"before": prior[i], "mean": jj, "spatial": j}
                w, nc = cluster(np.array(list(stages.values())).T)
                scores = {}
                target_scores = {}
                wt = weights(len(i), np.random.default_rng(1905)) / len(i)
                for stage, idx in stages.items():
                    q = x.iloc[idx]
                    assert q.sid.is_unique
                    for pid, sid in zip(ref.plateifu, q.sid):
                        pairs.append(dict(**meta, stage=stage, plateifu=pid, sid=sid))
                    for key in [
                        "logM",
                        "density_contrast",
                        "rate",
                        "frac",
                        proxy + "0",
                        proxy + "1",
                        proxy + "grad",
                        proxy + "mean",
                        "altgrad",
                    ]:
                        diff = q[key].values - ref[key].values
                        balance.append(
                            dict(
                                **meta,
                                stage=stage,
                                key=key,
                                mae=np.nanmean(abs(diff)),
                                bias=np.nanmean(diff),
                            )
                        )
                    for field in ["age", "light", "dn"]:
                        target_scores[stage, field] = wt @ (
                            q[field].values - ref[field].values
                        )
                        scores[stage, field] = w @ (q[field].values - ref[field].values)
                for (stage, field), s in scores.items():
                    for start in (
                        ["before", "mean"] if stage == "spatial" else ["before"]
                    ):
                        gain = abs(scores[start, field]) - abs(s)
                        alt = interval(
                            abs(target_scores[start, field])
                            - abs(target_scores[stage, field])
                        )
                        stats.append(
                            dict(
                                **meta,
                                n=len(i),
                                clusters=nc,
                                target_lo=alt["lo"],
                                target_hi=alt["hi"],
                                stage=stage,
                                start=start,
                                field=field,
                                **interval(s),
                                **{"gain_" + k: v for k, v in interval(gain).items()},
                            )
                        )
    for filename, rows in [
        ("assignments", pairs),
        ("balance", balance),
        ("gaps", stats),
    ]:
        pd.DataFrame(rows).drop_duplicates().to_csv(
            OUT / (filename + ".csv"), index=False
        )


if __name__ == "__main__":
    run()
