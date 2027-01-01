"""Forward project TNG star particles to two relative annuli for Step 21."""

from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from history_fetch import ROOT
from history_fit import window
from scipy.ndimage import gaussian_filter

DATA = ROOT / "data/adapt"
OUT = ROOT / "results/adapt"


def features(a, b):
    return {
        "age": a[0] - b[0],
        "Z": a[1] - b[1],
        "youngmean": (a[2] + b[2]) / 2,
        "younggrad": a[2] - b[2],
        "fitmean": (a[3] + b[3]) / 2,
        "fitgrad": a[3] - b[3],
    }


def project(r):
    r = SimpleNamespace(**r)
    with h5py.File(ROOT / f"data/{r.source}/derived/stars_{r.sid}.h5") as f:
        use = f["inside_3rhalf"][:].astype(bool)
        xyz = f["xyz_kpc"][:][use]
        mass = f["mass_msun"][:][use].astype(float)
        age = f["age_gyr"][:][use]
        z = f["metallicity"][:][use]
    val = np.stack(
        [
            np.ones_like(age),
            np.log10(age.clip(0.006, 15)),
            np.log10(z.clip(1e-6) / 0.0142),
            age <= 0.1,
            window(age),
        ]
    )
    rows = []
    n = 120
    u = (np.arange(n) + 0.5 - n / 2) / 20
    for v in range(3):
        xy = xyz[:, [v, (v + 1) % 3]]
        ev, vec = np.linalg.eigh((xy.T * mass) @ xy)
        ratio = max(0.2, np.sqrt(ev[0] / ev[1]))
        xy = xy @ vec[:, ::-1]
        rr = np.hypot(xy[:, 0], xy[:, 1] / ratio)
        idx = rr.argsort()
        re = rr[idx[np.searchsorted(mass[idx].cumsum(), mass.sum() / 2)]]
        pix = np.floor(xy / re * 20 + n / 2).astype(int)
        ok = ((pix >= 0) & (pix < n)).all(1)
        code = pix[ok, 0] + n * pix[ok, 1]
        maps = np.array(
            [
                np.bincount(code, (mass * field)[ok], minlength=n * n).reshape(n, n)
                for field in val
            ]
        )
        d = np.hypot(u[None, :], u[:, None] / ratio)
        for psf in [0.5, 0.3, 0.8]:
            blur = gaussian_filter(
                maps, (0, 20 * psf / 2.35482, 20 * psf / 2.35482), mode="constant"
            )
            q = blur[1:] / np.maximum(blur[0], 1e-30)
            a, b = [
                q[:, (d >= lo) & (d < hi)].mean(1)
                for lo, hi in [(0.3, 0.6), (1.2, 1.5)]
            ]
            rows.append(
                {
                    "sid": r.sid,
                    "fof": r.fof,
                    "view": v,
                    "psf": psf,
                    "re": re,
                    "ba": ratio,
                    "mu2": r.mu2,
                    "logM": r.logM,
                    **features(a, b),
                }
            )
    return rows


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    with ProcessPoolExecutor(5) as pool:
        a = pd.DataFrame(
            [v for rows in pool.map(project, g.to_dict("records")) for v in rows]
        )
    a.to_csv(DATA / "mock.csv", index=False)
