"""SubLink enclosed total mass, radii and instantaneous and integrated clocks."""

import h5py
import numpy as np
from dyn_radial import OUT, ROOT, TRACK, read, save
from memory_events import TIME
from track_measure import SCALE

# G in kpc (km/s)^2 per solar mass; kpc/(km/s) to Gyr
G = 4.30091727003628e-6


def tdyn(r, m):
    return 0.97779222168 * np.sqrt(r**3 / (G * m))


def build():
    plan = {(r["donor"], float(r["target"])): r for r in read(TRACK / "epochs.csv")}
    groups = {}
    for r in read(TRACK / "series.csv"):
        groups.setdefault(r["donor"], []).append(r)
    out = []
    for rows in groups.values():
        p = plan[rows[0]["donor"], 0]
        with h5py.File(ROOT / f"data/{p['source']}/raw/{p['sid']}_tree.h5") as f:
            index = {int(k): i for i, k in enumerate(f["SubhaloID"][:])}
            desc = f["DescendantID"][:]
            j = int(p["row"])
            chain = [j]
            while desc[j] != -1:
                j = index[int(desc[j])]
                chain.append(j)
            assert j == 0
            snaps = f["SnapNum"][:][chain].astype(int)
            a = SCALE[snaps]
            mass = f["SubhaloMassInHalfRad"][:][chain].astype(float) * 1e10 / 0.6774
            components = (
                f["SubhaloMassInHalfRadType"][:][chain].astype(float) * 1e10 / 0.6774
            )
            assert np.allclose(mass, components.sum(1), rtol=1e-5)
            radius = f["SubhaloHalfmassRadType"][:, 4][chain].astype(float) * a / 0.6774
            stellar = f["SubhaloMassType"][:, 4][chain].astype(float) * 1e10 / 0.6774
        t = TIME[snaps[0]] - TIME[snaps]
        assert (np.diff(t) > 0).all() and min(radius) > 0 and min(mass) > 0
        td = tdyn(radius, mass)
        integrated = np.r_[0, np.cumsum(np.diff(t) * 0.5 * (1 / td[:-1] + 1 / td[1:]))]
        for r in rows:
            i = chain.index(int(plan[r["donor"], float(r["target"])]["row"]))
            assert np.isclose(t[i], float(r["elapsed"])) and np.isclose(
                radius[i], float(r["radius"])
            )
            out.append(
                {
                    **r,
                    "group": int(np.digitize(float(r["mu"]), [0.25, 0.5])),
                    "mass_in_half": mass[i],
                    "stellar_in_half": components[i, 4],
                    "Mstar0": stellar[0],
                    "z0_merge": 1 / a[0] - 1,
                    "redshift": 1 / a[i] - 1,
                    "tdyn": td[i],
                    "tdyn0": td[0],
                    "dyn": t[i] / td[0],
                    "integral": integrated[i],
                    "instant": t[i] / td[i],
                }
            )
    save(OUT / "epochs.csv", out)
    for k in ["tdyn0", "tdyn", "Mstar0", "z0_merge"]:
        print(
            k,
            np.percentile(
                [r[k] for r in out if k == "tdyn" or not r["dyn"]], [0, 10, 50, 90, 100]
            ),
        )


if __name__ == "__main__":
    build()
