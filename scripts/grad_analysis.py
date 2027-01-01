"""Within-event contrasts, passive reference, gas stratification and clustered intervals."""

import pandas as pd
from grad_fetch import DATA, OUT, ROOT, h5py, np, read, save
from grad_post import contrast


def catalog(pre, lookup):
    def values(f, j):
        m1, m2 = [
            float(f[k][j, 4])
            for k in ["SubhaloMassInHalfRadType", "SubhaloMassInRadType"]
        ]
        z1, z2 = [
            float(f[k][j])
            for k in ["SubhaloStarMetallicityHalfRad", "SubhaloStarMetallicity"]
        ]
        outer = (z2 * m2 - z1 * m1) / (m2 - m1)
        assert min(z1, outer) > 0
        sfr = float(f["SubhaloSFRinRad"][j])
        return (
            np.log10(z1 / outer),
            np.log10(max(sfr / (m2 * 1e10 / 0.6774), 1e-13)),
            np.log10(m2 * 1e10 / 0.6774),
        )

    out = []
    for r in pre:
        with h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as f:
            for t, j in [(-0.6, r["row"])] + [
                (t, lookup[r["donor"], t]["row"])
                for t in (0, 0.15, 0.3, 0.6, 1, 1.5, 2, 3, 4)
            ]:
                z, s, m = values(f, int(j))
                out.append(
                    {
                        "sid": r["sid"],
                        "donor": r["donor"],
                        "target": t,
                        "Z_shell": z,
                        "ssfr": s,
                        "logM2": m,
                    }
                )
    save(OUT / "shells.csv", out)


def stats(mat, weights):
    est = mat.mean(0)
    draws = weights @ mat / weights.sum(1, keepdims=True)
    return np.vstack([est, np.quantile(draws, [0.025, 0.975], axis=0)]).T


def main():
    pre = read(OUT / "pre.csv")
    lookup = {
        (r["donor"], float(r["target"])): r
        for r in read(ROOT / "results/track/epochs.csv")
    }
    catalog(pre, lookup)
    p = pd.read_csv(OUT / "pre.csv", dtype={"donor": str})
    shell = pd.read_csv(OUT / "shells.csv", dtype={"donor": str})
    post = pd.read_csv(OUT / "post.csv", dtype={"donor": str}).merge(
        shell, on=["sid", "donor", "target"], validate="one_to_one"
    )
    initial = shell[shell.target < 0].set_index("donor").loc[p.donor]
    tmp = []
    times = sorted(post.target.unique())
    for donor in p.donor:
        file = DATA / f"pre/{donor}.npz"
        if not file.exists():
            continue
        with np.load(file) as a:
            r, h, m, age, z = [a[k] for k in ["r", "half", "m", "age", "Z"]]
        for row in post[post.donor == donor].itertuples():
            pa, pz = contrast(r, h, m, age + row.dt, z, m > 0)
            raw = contrast(r, h, m, age, z, m > 0)[0]
            tmp.append(
                {
                    "donor": donor,
                    "target": row.target,
                    "passive_age": pa,
                    "pre_age": raw,
                    "pre_Z": pz,
                }
            )
    post = post.merge(pd.DataFrame(tmp), on=["donor", "target"], how="left")
    for k in ["age", "Z"]:
        post[f"new_{k}"] = post[f"all_{k}"] - post[f"old_{k}"]
        post[f"partner_{k}"] = post[f"all_{k}"] - post[f"noside_{k}"]
        post[f"change_{k}"] = post[f"all_{k}"] - post[f"pre_{k}"]
    post["excess_age"] = post.all_age - post.passive_age
    for k in ["Z_shell", "ssfr"]:
        post["delta_" + k] = post[k] - post.donor.map(initial[k])
    post.to_csv(OUT / "contrasts.csv", index=False)
    keys = [
        "all_age",
        "all_Z",
        "inner_new",
        "inner_partner",
        "new_age",
        "new_Z",
        "partner_age",
        "partner_Z",
        "delta_Z_shell",
        "delta_ssfr",
        "Z_shell",
        "ssfr",
        "change_age",
        "change_Z",
        "excess_age",
    ]
    hosts, ix = np.unique(p.sid, return_inverse=True)
    w = np.random.default_rng(473).multinomial(
        len(hosts), np.ones(len(hosts)) / len(hosts), size=3000
    )[:, ix]
    cov = np.c_[np.ones(len(p)), np.log10(p.mu), p.lo, initial.logM2]
    rows = []
    band = {}
    for t in times:
        vals = post[post.target == t].set_index("donor").loc[p.donor]
        for cut in [0.1, 0.2, 0.3]:
            gas = p.gas.to_numpy() >= cut
            for subset, cols in [("all", keys[:-3]), ("before", keys[-3:])]:
                a = vals[cols].to_numpy()
                use = np.isfinite(a).all(1)
                for name, mask in [
                    ("pooled", use),
                    ("wet", use & gas),
                    ("dry", use & ~gas),
                ]:
                    if not mask.any():
                        continue
                    sub = w[:, mask]
                    for k, (est, lo, hi) in zip(
                        cols, stats(a[mask], sub[sub.sum(1) > 0])
                    ):
                        rows.append(
                            {
                                "cut": cut,
                                "time": t,
                                "sample": subset,
                                "group": name,
                                "n": mask.sum(),
                                "field": k,
                                "value": est,
                                "lo": lo,
                                "hi": hi,
                            }
                        )
                if min(sum(use & gas), sum(use & ~gas)) < 10:
                    continue
                design = np.c_[cov, gas][use]
                weights = np.vstack([np.ones(use.sum()), w[:, use]])
                gram = np.einsum("ni,nj->nij", design, design)
                lhs = (weights @ gram.reshape(use.sum(), -1)).reshape(-1, 5, 5)
                coef = (np.linalg.pinv(lhs)[:, -1, :] @ design.T) * weights
                result = coef @ a[use]
                for k, v in zip(cols, result.T):
                    if cut == 0.2 and k in [
                        "all_age",
                        "delta_Z_shell",
                        "inner_new",
                        "partner_Z",
                    ]:
                        band.setdefault(k, []).append(v)
                    lo, hi = np.quantile(v[1:], [0.025, 0.975])
                    rows.append(
                        {
                            "cut": cut,
                            "time": t,
                            "sample": subset,
                            "group": "wet_minus_dry_adj",
                            "n": use.sum(),
                            "field": k,
                            "value": v[0],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    simultaneous = []
    for field, series in band.items():
        data = np.stack(series)
        sd = data[:, 1:].std(axis=1)
        crit = np.quantile(
            np.max(abs(data[:, 1:] - data[:, [0]]) / sd[:, None], axis=0), 0.95
        )
        for t, m, h in zip(times, data[:, 0], crit * sd):
            simultaneous.append(
                {"field": field, "time": t, "adjusted": m, "lo": m - h, "hi": m + h}
            )
    save(OUT / "bands.csv", simultaneous)
    save(OUT / "effects.csv", rows)
    print("pre gradient sample", post.pre_Z.notna().sum() / 9)


if __name__ == "__main__":
    main()
