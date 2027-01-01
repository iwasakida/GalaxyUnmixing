"""Same-epoch, distinct z=0 hosts without recent mergers as a trend control."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from grad_fetch import OUT, ROOT, TIME, read, save
from obs_summary import bootstrap
from scipy.optimize import linear_sum_assignment


def branch(r):
    with h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as f:
        lookup = {int(k): j for j, k in enumerate(f["SubhaloID"][:])}
        snap = f["SnapNum"][:]
        fp = f["FirstProgenitorID"][:]
        nxt = f["NextProgenitorID"][:]
        m = f["SubhaloMassType"][:, 4]
        number = f["SubhaloLenType"][:, 4]

        def walk(j):
            while j is not None:
                yield j
                j = lookup.get(int(fp[j]))

        trunk = {int(snap[j]): j for j in walk(0)}
        z1, z2, m1, m2, sfr = [
            f[k][:]
            for k in [
                "SubhaloStarMetallicityHalfRad",
                "SubhaloStarMetallicity",
                "SubhaloMassInHalfRadType",
                "SubhaloMassInRadType",
                "SubhaloSFRinRad",
            ]
        ]
        events = []
        props = {}
        for s, j in trunk.items():
            a, b = float(m1[j, 4]), float(m2[j, 4])
            if b > a > 0 and b * z2[j] > a * z1[j] > 0:
                props[s] = (
                    np.log10(b * 1e10 / 0.6774),
                    np.log10(z1[j] * (b - a) / (b * z2[j] - a * z1[j])),
                    np.log10(max(sfr[j] / (b * 1e10 / 0.6774), 1e-13)),
                )
            fpi = lookup.get(int(fp[j]))
            if fpi is None:
                continue
            k = lookup.get(int(nxt[fpi]))
            while k is not None:
                peak = max(walk(k), key=lambda u: m[u])
                pri = trunk.get(int(snap[peak]))
                if (
                    pri is not None
                    and min(m[peak], m[pri]) > 0
                    and min(number[peak], number[pri]) >= 50
                    and min(m[peak], m[pri]) / max(m[peak], m[pri]) >= 0.1
                ):
                    events.append(TIME[s])
                k = lookup.get(int(nxt[k]))
    return int(r["sid"]), (props, np.array(events))


def main():
    with ProcessPoolExecutor(5) as pool:
        hosts = dict(
            pool.map(branch, read(ROOT / "results/detection/galaxies.csv"), chunksize=5)
        )
    rows = read(OUT / "pre.csv")
    t0 = {
        r["donor"]: int(r["snap"])
        for r in read(ROOT / "results/track/epochs.csv")
        if float(r["target"]) == 0
    }
    control = sorted(set(hosts) - {int(r["sid"]) for r in rows})
    costs = np.full((len(rows), len(control)), 1e6)
    records = {}
    for i, r in enumerate(rows):
        before = int(r["snap"])
        after = t0[r["donor"]]
        sid = int(r["sid"])
        a = hosts[sid][0]
        m, z, s = a[before]
        for j, c in enumerate(control):
            b, events = hosts[c]
            if before not in b or after not in b:
                continue
            if ((events >= TIME[after] - 0.3) & (events <= TIME[before] + 0.3)).any():
                continue
            mm, zz, ss = b[before]
            if abs(m - mm) > 0.15 or abs(z - zz) > 0.1 or abs(s - ss) > 0.6:
                continue
            costs[i, j] = np.linalg.norm(
                [(m - mm) / 0.15, (z - zz) / 0.1, (s - ss) / 0.6]
            )
            records[i, j] = {
                "donor": r["donor"],
                "sid": sid,
                "comparison": c,
                "gas": r["gas"],
                "pre_snap": before,
                "end_snap": after,
                "dm": m - mm,
                "dz": z - zz,
                "ds": s - ss,
                "treated": a[after][1] - z,
                "control": b[after][1] - zz,
            }
    a, b = linear_sum_assignment(costs)
    pairs = pd.DataFrame([records[i, j] for i, j in zip(a, b) if (i, j) in records])
    assert pairs.comparison.is_unique and set(pairs.sid).isdisjoint(pairs.comparison)
    pairs["difference"] = pairs.treated - pairs.control
    pairs.to_csv(OUT / "matched.csv", index=False)
    res = []
    for label, d in [
        ("all", pairs),
        ("wet", pairs[pairs.gas.astype(float) >= 0.2]),
        ("dry", pairs[pairs.gas.astype(float) < 0.2]),
    ]:
        w = bootstrap(d.sid.to_numpy(), np.random.default_rng(488))
        for k in ["dm", "dz", "ds", "treated", "control", "difference"]:
            v = d[k].to_numpy()
            lo, hi = np.quantile(w @ v, [0.025, 0.975])
            res.append(
                {
                    "group": label,
                    "n": len(v),
                    "hosts": d.sid.nunique(),
                    "field": k,
                    "value": v.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
    save(OUT / "matched_summary.csv", res)


if __name__ == "__main__":
    main()
