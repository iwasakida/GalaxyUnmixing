"""Build the companion and host attenuation catalogue once per simulation."""

import h5py
import numpy as np
import pandas as pd
from labelswap_render import COSMO, DATA, PIX, ROOT, N, Z
from scipy.spatial import cKDTree

DEST = ROOT / "data/scene"
H = 0.6774
Y, X = (np.indices((N, N)) - N / 2 + 0.5) * PIX
R = np.hypot(X, Y)


def catalog(key, col=None):
    name = "Subhalo" + key
    with h5py.File(
        ROOT.parent / "MergerTreeInfoLimit/data/raw/snap99" / f"{name}.hdf5"
    ) as f:
        arr = f["Subhalo"][name]
        return arr[:] if col is None else arr[:, col]


def extinction(a, r):
    return a * np.exp(-R / r)


def main():
    DEST.mkdir(exist_ok=True)
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    pos = catalog("Pos").astype(float) % 75000
    mag = catalog("StellarPhotometrics", 5)
    radius = catalog("HalfmassRadType", 4) / H
    ids = np.flatnonzero(
        catalog("Flag")
        & (catalog("MassType", 4) * 1e10 / H >= 1e8)
        & (mag > -30)
        & (mag < -10)
    )
    tree = cKDTree(pos[ids], boxsize=75000)
    dm = COSMO.distmod(Z).value
    rows = []
    neighbors = []
    for t in g.itertuples():
        s = t.sid
        nearby = ids[tree.query_ball_point(pos[s], 1001 * H)]
        delta = ((pos[nearby] - pos[s] + 37500) % 75000 - 37500) / H
        with h5py.File(ROOT / f"data/{t.source}/raw/{s}_tree.h5") as f:
            assert f["SubfindID"][0] == s and f["SnapNum"][0] == 99
            gas = f["SubhaloMassInRadType"][0, 0] * 1e10 / H
            metal = f["SubhaloGasMetallicity"][0]
        r = 10**t.logR
        a = min(
            3,
            gas / (2 * np.pi * r**2 * 1e6 * (1 - 3 * np.exp(-2))) * metal / 0.0142 / 20,
        )
        av = extinction(a, r)
        with np.load(DATA / f"r_{s}.npz") as f:
            frames = f["r"].astype(float)
        for v, im in enumerate(frames):
            x, y, z = np.roll(delta, -v, axis=1).T
            sel = (nearby != s) & (np.hypot(x, y) <= 35) & (abs(z) <= 1000)
            for j in np.where(sel)[0]:
                i = nearby[j]
                neighbors.append(
                    {
                        "sid": s,
                        "view": v,
                        "other": i,
                        "x": x[j],
                        "y": y[j],
                        "z": z[j],
                        "re": max(0.5, 0.75 * radius[i]),
                        "flux": 10 ** (0.4 * (22.5 - mag[i] - dm)),
                    }
                )
            rings = [
                -2.5 * np.log10(np.average(10 ** (-0.4 * av[m]), weights=im[m]))
                for m in [R < 2, (R >= 2) & (R < 4)]
            ]
            rows.append(
                {
                    "sid": s,
                    "view": v,
                    "r": r,
                    "a": a,
                    "gas": gas,
                    "metal": metal,
                    "av0": rings[0],
                    "av1": rings[1],
                    "count": sel.sum(),
                }
            )
    df = pd.DataFrame(rows)
    print(df[["a", "av0", "count"]].describe(), (df["count"] > 0).sum())
    df.to_csv(DEST / "inputs.csv", index=False)
    pd.DataFrame(neighbors).to_csv(DEST / "companions.csv", index=False)


if __name__ == "__main__":
    main()
