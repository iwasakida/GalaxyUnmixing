"""Present-day merger detection. Labels use all incoming branches of the trunk."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from cap_maps import OBS, OLD, ROOT, read, render
from memory_events import TIME, save

DATA = ROOT / "data/detection"
OUT = ROOT / "results/detection"


def events(f):
    ids = f["SubhaloID"][:]
    row = {int(k): i for i, k in enumerate(ids)}
    first = f["FirstProgenitorID"][:]
    nxt = f["NextProgenitorID"][:]
    snap = f["SnapNum"][:]
    mass = f["SubhaloMassType"][:, 4].astype(float)
    count = f["SubhaloLenType"][:, 4]

    group = f["SubhaloGrNr"][:]

    def chain(i):
        while i is not None:
            yield i
            i = row.get(int(first[i]))

    trunk = {int(snap[i]): i for i in chain(0)}
    assert TIME[min(trunk)] > 4
    ev = []
    for s, i in trunk.items():
        if TIME[s] > 4:
            continue
        fp = row.get(int(first[i]))
        if fp is None:
            continue
        j = row.get(int(nxt[fp]))
        while j is not None:
            branch = list(chain(j))
            peak = max(branch, key=lambda k: mass[k])
            pri = trunk.get(int(snap[peak]))
            if pri is not None and min(mass[peak], mass[pri]) > 0:
                mu = min(mass[peak], mass[pri]) / max(mass[peak], mass[pri])
                distinct = any(
                    snap[k] in trunk and group[k] != group[trunk[snap[k]]]
                    for k in branch
                )
                ev.append(
                    (s, mu, min(count[peak], count[pri]), len(branch) >= 3 and distinct)
                )
            j = row.get(int(nxt[j]))
    return ev


def one(p):
    sid = int(p.stem[6:])
    with h5py.File(p.parents[1] / "raw" / f"{sid}_tree.h5") as f:
        assert f["SubfindID"][0] == sid and f["SnapNum"][0] == 99
        ev = events(f)
        fof = int(f["SubhaloGrNr"][0])
    with h5py.File(p) as f:
        use = f["inside_3rhalf"][:].astype(bool)
        stars = {
            k: f[k][:][use]
            for k in ("xyz_kpc", "mass_msun", "age_gyr", "metallicity", "velocity_kms")
        }
        rec = {
            "sid": sid,
            "fof": fof,
            "source": p.parents[1].name,
            "logM": np.log10(stars["mass_msun"].sum()),
            "logR": np.log10(f.attrs["rhalf_kpc"]),
        }
    for t in [1, 2, 4]:
        rec[f"mu{t}"] = max(
            (mu for s, mu, n, _ in ev if TIME[s] <= t and n >= 50), default=0.0
        )
        rec[f"past{t}"] = max(
            (mu for s, mu, n, _ in ev if TIME[s] <= t and s < 99), default=0.0
        )
        rec[f"any{t}"] = max((mu for s, mu, n, _ in ev if TIME[s] <= t), default=0.0)
    rec["strict2"] = max(
        (mu for s, mu, n, ok in ev if TIME[s] <= 2 and n >= 50 and ok), default=0.0
    )
    names = read(OLD / "templates.csv")
    choices = np.random.default_rng([467, sid]).choice(15, 3, replace=False)
    z = [
        render(
            stars, dict(np.load(OBS / f"raw/{names[j]['template']}.npz")), v, sid, 99
        )[2]
        for v, j in enumerate(choices)
    ]
    return rec, z


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    stars = sorted(ROOT.glob("data/*/derived/stars_*.h5"))
    with ProcessPoolExecutor(6) as pool:
        rows, z = zip(*pool.map(one, stars, chunksize=3))
    assert len({r["fof"] for r in rows}) == len(rows) == 420
    assert np.isfinite(z).all()
    save(OUT / "galaxies.csv", rows)
    np.savez_compressed(DATA / "features.npz", x=np.array(z, dtype="f4"))
    print({k: sum(r[k] >= 0.25 for r in rows) for k in list(rows[0])[5:]})
