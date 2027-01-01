"""A common rest-frame aperture fit with and without continuum freedom."""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd
from common_fetch import RES, ROOT, SAVE, geometry, plan
from ppxf.ppxf import ppxf
from ppxf.ppxf_util import vac_to_air
from scipy.ndimage import gaussian_filter1d
from spec_forward import LIB, bracket, kernel, library

C = 299792.458
DV = C * np.log(10.0) * 0.0001
W = 3800 * np.exp(np.arange(1240) * DV / C)
GOOD = np.ones(len(W), bool)
GOOD[:22] = False
GOOD[-22:] = False
for line in [3835, 3869, 3889, 3968, 3970, 4102, 4340, 4363, 4686, 4861, 4959, 5007]:
    GOOD &= abs(W - line) > line * 650 / C


@lru_cache
def ssp():
    with np.load(LIB) as a:
        use = (a["lam"] > 3700) & (a["lam"] < 5200)
        flux = (a["templates"][use, :-1, :] / a["masses"][None, :-1, :]).reshape(
            use.sum(), -1
        )
        templates = np.column_stack(
            [np.interp(W, a["lam"][use], col) for col in flux.T]
        )
    return templates


def fit(y, ok, degree, full=False, details=False):
    _, _, labels, _, idx, *_ = library()
    if full:
        idx = np.arange(len(labels))
    tpl = ssp()[:, idx]
    scale = tpl.mean(0)
    norm = y / np.median(y[ok])
    fit = ppxf(
        tpl / scale,
        norm,
        np.ones(len(y)),
        DV,
        [0, 145],
        moments=2,
        degree=-1,
        mdegree=degree,
        goodpixels=np.flatnonzero(ok),
        quiet=True,
        bounds=[[-500, 500], [15, 430]],
        linear_method="lsq_box",
    )
    w = fit.weights / scale
    if details:
        return fit, norm, labels[idx], w / w.sum()
    age, z = w @ labels[idx] / w.sum()
    light = fit.weights @ labels[idx, 0] / fit.weights.sum()
    rms = np.std((norm - fit.bestfit)[ok])
    return [age, z, light, *fit.sol, rms, fit.status]


def mock(r):
    age, metals, labels, *_ = library()
    _, d, ok, h, kpc = geometry(r)
    sig = float(h["psf"]) / 0.5 / 2.35482
    ky = kernel(len(d), float(h["cy"]), sig)
    kx = kernel(d.shape[1], float(h["cx"]), sig)
    response = np.stack(
        [
            ky.T @ mask.astype(float) @ kx
            for mask in (ok & (d < 2), ok & (d >= 2) & (d < 4))
        ]
    )
    with h5py.File(ROOT / f"data/{r['source']}/derived/stars_{r['sid']}.h5") as f:
        use = f["inside_3rhalf"][:].astype(bool)
        xyz = f["xyz_kpc"][:][use]
        vel = f["velocity_kms"][:][use]
        m = f["mass_msun"][:][use].astype(float)
        a = np.log10(f["age_gyr"][:][use].clip(0.001))
        z = np.log10(f["metallicity"][:][use].clip(1e-6) / 0.0142)
    pieces = [
        (i * len(metals) + j, wi * wj)
        for i, wi in bracket(age, a)
        for j, wj in bracket(metals, z)
    ]
    output = []
    for v in range(3):
        pix = np.floor(xyz[:, [v, (v + 1) % 3]] * 4 / kpc + 96).astype(int)
        take = ((pix >= 0) & (pix < 192)).all(1)
        x, y = pix[take].T
        velocity = vel[take, (v + 2) % 3]
        rings = []
        for aperture in response:
            weight = m[take] * aperture[y, x]
            weight /= weight.sum()
            disp = np.sqrt(
                np.average((velocity - weight @ velocity) ** 2, weights=weight)
            )
            mass = sum(
                np.bincount(j[take], weights=weight * w[take], minlength=len(labels))
                for j, w in pieces
            )
            flux = ssp() @ mass
            spectrum = gaussian_filter1d(flux, disp / DV)
            rings.append(
                (
                    spectrum / np.median(spectrum),
                    float(weight @ a[take]),
                    float(mass @ labels[:, 0]),
                )
            )
        output.append(rings)
    return output


def dn(y):
    x = y * W**2
    return x[(W >= 4000) & (W < 4100)].mean() / x[(W >= 3850) & (W < 3950)].mean()


def run(r):
    pid = r["plateifu"]
    with np.load(SAVE / f"{pid}.npz") as obs:
        wave = vac_to_air(obs["wave"] / (1 + r["z"]))
        if wave[-1] < W[-1]:
            return []
        real = np.array([np.interp(W, wave, x) for x in obs["flux"]])
        mask = np.array([np.interp(W, wave, c) > 0.98 for c in obs["coverage"]])
    sims = mock(r)
    out = []
    for k in range(2):
        good = mask[k] & GOOD & np.isfinite(real[k]) & (real[k] > 0)
        if good.sum() < 0.9 * GOOD.sum():
            return []
        y = real[k] / np.median(real[k, good])
        noise = np.median(abs(np.diff(y, 2)[good[1:-1]])) / 0.67449 / np.sqrt(6)
        rng = np.random.default_rng([1702, r["sid"], k])
        inputs = [("real", -1, y, np.nan, np.nan)]
        for v, rings in enumerate(sims):
            flux, a, b = rings[k]
            inputs.append(("mock", v, flux + noise * rng.normal(size=len(W)), a, b))
            inputs.append(("clean", v, flux, a, b))
        for kind, v, signal, raw, grid in inputs:
            for degree, full in (
                [(6, False), (6, True)]
                if kind == "clean"
                else [(0, False), (6, False), (6, True)]
            ):
                age, z, light, vel, sigma, rms, status = fit(signal, good, degree, full)
                out.append(
                    {
                        "plateifu": pid,
                        "sid": r["sid"],
                        "ring": k,
                        "kind": kind,
                        "view": v,
                        "degree": degree,
                        "ages": 24 if full else 8,
                        "age": age,
                        "Z": z,
                        "light": light,
                        "vel": vel,
                        "sigma": sigma,
                        "rms": rms,
                        "status": status,
                        "dn": dn(signal),
                        "raw": raw,
                        "grid": grid,
                        "noise": noise,
                        "n": good.sum(),
                    }
                )
    return out


def cache(r):
    p = RES / (r["plateifu"] + ".csv")
    if p.exists():
        return
    rows = run(r)
    if rows:
        pd.DataFrame(rows).to_csv(p, index=False)
        print(r["plateifu"], flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(
            pool.map(
                cache, [r for r in plan() if (SAVE / (r["plateifu"] + ".npz")).exists()]
            )
        )
