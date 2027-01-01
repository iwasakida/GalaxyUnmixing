"""Dust-free SDSS r forward images, independent of the tree and classification."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from speclite.filters import load_filter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/labelswap"
OUT = ROOT / "results/labelswap"
N = 152
Z = 0.05
COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
PIX = 0.396 * COSMO.kpc_proper_per_arcmin(Z).value / 60


@lru_cache
def light():
    with np.load(ROOT / "data/spectra/emiles.npz") as t:
        wave = t["lam"] * (1 + Z)
        mask = (wave > 5200) & (wave < 7400)
        lam = wave[mask]
        response = load_filter("sdss2010-r")(lam)
        spec = t["templates"][mask, :-1, :] / t["masses"][None, :-1, :]
        unit = (
            3.828e33
            / (4 * np.pi * COSMO.luminosity_distance(Z).to("cm").value ** 2)
            / (1 + Z)
            / 3.631e-29
        )
        band = (
            (spec * (response * lam)[:, None, None]).sum(0)
            / (response / lam).sum()
            / 2.99792458e18
            * unit
        )
        grid = (np.log10(t["ages"][:-1]), t["metals"])
    return RegularGridInterpolator(grid, band)


def run(r):
    sid = r["sid"]
    dest = DATA / f"r_{sid}.npz"
    if dest.exists():
        return
    with h5py.File(ROOT / f"data/{r['source']}/derived/stars_{sid}.h5") as f:
        xyz = f["xyz_kpc"][:]
        age = np.log10(f["age_gyr"][:].clip(0.001))
        metal = np.log10(f["metallicity"][:].clip(1e-7) / 0.0142)
        mass = f["mass_msun"][:].astype(float)
    lib = light()
    flux = mass * lib(
        tuple(
            np.clip(a.astype(float), g.min(), g.max())
            for a, g in zip([age, metal], lib.grid)
        )
    )
    out = []
    for view in range(3):
        x, y = (xyz[:, [view, (view + 1) % 3]] / PIX + N / 2 - 0.5).T
        take = (x >= 0) & (x < N - 1) & (y >= 0) & (y < N - 1)
        ix, iy = x[take].astype(int), y[take].astype(int)
        u, v = x[take] - ix, y[take] - iy
        base = ix + iy * N
        img = sum(
            np.bincount(base + k, flux[take] * w, minlength=N * N)
            for k, w in [
                (0, (1 - u) * (1 - v)),
                (1, u * (1 - v)),
                (N, (1 - u) * v),
                (N + 1, u * v),
            ]
        )
        out.append(img.reshape(N, N))
    np.savez_compressed(dest, r=np.array(out, dtype="f4"))


def image(sid, view, psf=1.4, noise=0.025):
    with np.load(DATA / f"r_{sid}.npz") as t:
        raw = t["r"][view].astype(float)
    signal = gaussian_filter(raw, psf / 0.396 / 2.35482, mode="constant")
    return signal + np.random.default_rng([2301, sid, view]).normal(
        size=signal.shape
    ) * np.sqrt(noise**2 + signal * 0.005 / 4.7)


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, g.to_dict("records")))
