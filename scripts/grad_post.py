"""Decompose intrinsic radial contrasts into stellar cohort contributions."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from grad_fetch import OUT, ROOT, read, save
from memory_events import TIME
from track_measure import snapshot


def contrast(rad, half, m, age, z, select):
    x = rad / half
    mask = [select & (x < 0.5), select & (x >= 1) & (x < 2)]
    if min(a.sum() for a in mask) < 30:
        return np.full(2, np.nan)

    def mean(v):
        return np.array([np.average(v[a], weights=m[a]) for a in mask])

    return np.array([np.log10(mean(v).clip(1e-10)) @ [1, -1] for v in (age, z)])


def event(job):
    pre, rows = job
    with h5py.File(ROOT / f"data/track/events/{pre['donor']}.h5") as f:
        side = f["side"][:]
    records = []
    with h5py.File(ROOT / f"data/{pre['source']}/raw/{pre['sid']}_tree.h5") as tree:
        for r in rows:
            ids, s, r3 = snapshot(r, tree)
            rad = np.linalg.norm(s["xyz_kpc"], axis=1)
            age, z, m = s["age_gyr"], s["metallicity"], s["mass_msun"]
            dt = TIME[int(pre["snap"])] - TIME[int(r["snap"])]
            old = age >= dt - 1e-6
            partner = np.isin(ids, side)
            assert len(side) == partner.sum()
            inner = rad < r3 / 6
            row = {
                "sid": r["sid"],
                "donor": r["donor"],
                "target": r["target"],
                "elapsed": r["elapsed"],
                "dt": dt,
                "half": r3 / 3,
                "log_mass": np.log10(m.sum()),
                "sfr": float(tree["SubhaloSFRinRad"][int(r["row"])]),
                "inner_new": m[inner & ~old].sum() / m[inner].sum(),
                "inner_partner": m[inner & partner].sum() / m[inner].sum(),
            }
            for mode, use in [
                ("all", m > 0),
                ("old", old),
                ("noside", ~partner),
                ("mainold", old & ~partner),
            ]:
                a, b = contrast(rad, r3 / 3, m, age, z, use)
                row[mode + "_age"] = a
                row[mode + "_Z"] = b
            records.append(row)
    return records


if __name__ == "__main__":
    rows = read(ROOT / "results/track/epochs.csv")
    groups = {r["donor"]: [] for r in read(OUT / "pre.csv")}
    for r in rows:
        if r["donor"] in groups and float(r["target"]) <= 4:
            groups[r["donor"]].append(r)
    assert all(len(v) == 9 for v in groups.values())
    with ProcessPoolExecutor(5) as pool:
        results = [
            r
            for rows in pool.map(
                event, [(p, groups[p["donor"]]) for p in read(OUT / "pre.csv")]
            )
            for r in rows
        ]
    save(OUT / "post.csv", results)
