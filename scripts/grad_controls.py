"""Pre-trend checks and adjusted gas contrasts at fixed time."""

import pandas as pd
from grad_fetch import OUT, ROOT, TIME, h5py, np, save
from memory_bits import FIELDS
from obs_summary import bootstrap


def estimate(x, y, w):
    xx = np.einsum("ni,nj->nij", x, x)
    z = (w @ xx.reshape(len(x), -1)).reshape(-1, x.shape[1], x.shape[1])
    coef = (np.linalg.pinv(z)[:, -1] @ x.T) * w
    vals = coef @ y
    return [vals[0], *np.quantile(vals[1:], [0.025, 0.975])]


def pretrend(p):
    rows = []
    for r in p.itertuples():
        with h5py.File(ROOT / f"data/{r.source}/raw/{r.sid}_tree.h5") as f:
            row = {int(k): j for j, k in enumerate(f["SubhaloID"][:])}
            snap = f["SnapNum"][:]
            first = f["FirstProgenitorID"][:]
            j = r.row
            indices = [j]
            while TIME[snap[j]] - r.lo < 1.6 and int(first[j]) in row:
                j = row[int(first[j])]
                indices.append(j)
            before = min(
                indices, key=lambda k: abs(TIME[snap[k]] - r.lo + 2 * r.elapsed)
            )
            if before == r.row:
                continue
            m1, m2 = [
                float(f[k][before, 4])
                for k in ["SubhaloMassInHalfRadType", "SubhaloMassInRadType"]
            ]
            a, b = [
                float(f[k][before])
                for k in ["SubhaloStarMetallicityHalfRad", "SubhaloStarMetallicity"]
            ]
            if m2 <= m1 or b * m2 <= a * m1 or a <= 0:
                continue
            rows.append(
                {
                    "donor": r.donor,
                    "sid": r.sid,
                    "early": np.log10(a * (m2 - m1) / (b * m2 - a * m1)),
                    "early_time": float(r.lo - TIME[snap[before]]),
                }
            )
    d = pd.DataFrame(rows).set_index("donor")
    q = pd.read_csv(OUT / "shells.csv", dtype={"donor": str}).pivot(
        index="donor", columns="target", values="Z_shell"
    )
    d["pre"] = q[-0.6]
    d["after"] = q[0]
    d["before_change"] = d.pre - d.early
    d["after_change"] = d.after - d.pre
    d["difference"] = d.after_change - d.before_change
    d.to_csv(OUT / "pretrend.csv")
    w = bootstrap(d.sid.to_numpy(), np.random.default_rng(482))
    results = []
    for k in ["before_change", "after_change", "difference"]:
        v = d[k].to_numpy()
        lo, hi = np.quantile(w @ v, [0.025, 0.975])
        results.append({"n": len(v), "field": k, "mean": v.mean(), "lo": lo, "hi": hi})
    save(OUT / "trend_summary.csv", results)


def adjust(p):
    def table(path):
        return pd.read_csv(ROOT / path, dtype={"donor": str})

    d = table("results/dynamics/epochs.csv")
    data = table("results/observing/events.csv").query("zone==0 and case=='mock'")
    ideal = (
        table("results/dynamics/radial.csv")
        .query("zone==0 and cut==20")
        .rename(columns={"target": "time"})
    )
    ideal[FIELDS] *= 1000
    p = p.set_index("donor").loc[sorted(data.donor.unique())]
    a = d[d.target == 0].set_index("donor").loc[p.index]
    w = bootstrap(p.sid.to_numpy(), np.random.default_rng(483))
    w = np.vstack([np.ones(len(p)), w])
    results = []
    for name, df in [("ideal", ideal), ("mock", data)]:
        initial = df[df.time == 0].set_index("donor").loc[p.index]
        for t in [1, 2, 4]:
            now = df[df.time == t].set_index("donor").loc[p.index]
            cur = d[d.target == t].set_index("donor").loc[p.index]
            for field in FIELDS:
                z = now[field].to_numpy()
                raw = np.c_[
                    np.ones(len(p)), np.log10(p.mu), p.lo, np.log10(a.stellar_in_half)
                ]
                for case, design in [
                    ("basic", raw),
                    (
                        "adjusted",
                        np.c_[
                            raw,
                            initial[field],
                            np.log10(cur.radius),
                            np.log10(cur.n_side),
                        ],
                    ),
                ]:
                    x = np.c_[design, p.gas >= 0.2]
                    val, lo, hi = estimate(x, z, w)
                    results.append(
                        {
                            "mode": name,
                            "time": t,
                            "field": field,
                            "controls": case,
                            "wet_minus_dry": val,
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    save(OUT / "adjusted_memory.csv", results)


if __name__ == "__main__":
    p = pd.read_csv(OUT / "pre.csv", dtype={"donor": str})
    pretrend(p)
    adjust(p)
