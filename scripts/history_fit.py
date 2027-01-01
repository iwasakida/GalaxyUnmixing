"""Recover age-bin mass fractions from both spectra and compare against TNG particle ages."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from common_fetch import SAVE, geometry, plan
from common_fit import DV, GOOD, W, kernel, library, mock, ppxf, ssp, vac_to_air
from history_fetch import DATA, ROOT


def window(age):
    return (age >= 1 - 1e-6) & (age <= 3 + 1e-6)


def infer(y, ok):
    tpl = ssp()
    norm = tpl.mean(0)
    pp = ppxf(
        tpl / norm,
        y / np.median(y[ok]),
        np.ones(len(y)),
        DV,
        [0, 145],
        moments=2,
        degree=-1,
        mdegree=6,
        goodpixels=np.flatnonzero(ok),
        quiet=True,
        bounds=[[-500, 500], [15, 430]],
        linear_method="lsq_box",
        regul=1.0,
        reg_dim=(24, 6),
        reg_ord=2,
    )
    assert pp.status > 0
    mass = pp.weights / norm
    return (mass / mass.sum()).reshape(24, 6).sum(1)


def truth(r):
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
        m = f["mass_msun"][:][use].astype(float)
        age = f["age_gyr"][:][use]
    out = []
    for v in range(3):
        pix = np.floor(xyz[:, [v, (v + 1) % 3]] * 4 / kpc + 96).astype(int)
        take = ((pix >= 0) & (pix < 192)).all(1)
        x, y = pix[take].T
        w = m[take] * response[:, y, x]
        out.append(w[:, window(age[take])].sum(1) / w.sum(1))
    return np.array(out)


def run(r, destination=DATA, attenuation=None):
    pid = r["plateifu"]
    sid = r["sid"]
    path = destination / f"fit_{sid}.npz"
    if path.exists():
        return
    with np.load(SAVE / f"{pid}.npz") as obs:
        wave = vac_to_air(obs["wave"] / (1 + r["z"]))
        real = np.array([np.interp(W, wave, x) for x in obs["flux"]])
        mask = np.array([np.interp(W, wave, c) > 0.98 for c in obs["coverage"]])
    sims = mock(r)
    weights = np.zeros((4, 2, 24))
    for k in [0, 1]:
        good = mask[k] & GOOD & np.isfinite(real[k]) & (real[k] > 0)
        y = real[k] / np.median(real[k, good])
        if r["original"]:
            weights[3, k] = infer(y, good)
        noise = np.median(abs(np.diff(y, 2)[good[1:-1]])) / 0.67449 / np.sqrt(6)
        rng = np.random.default_rng([1702, sid, k])
        for v, rings in enumerate(sims):
            flux = rings[k][0]
            if attenuation is not None:
                from common_dust import screen

                flux = screen(flux, attenuation[v, k])
            signal = flux + noise * rng.normal(size=len(W))
            weights[v, k] = infer(signal, good)
    np.savez_compressed(
        path,
        mock=weights[:3],
        real=weights[3] if r["original"] else np.empty((0, 24)),
        template=pid,
        truth=truth(r) if attenuation is None else np.empty(0),
        ages=10 ** library()[0],
    )


def jobs():
    lookup = {r["plateifu"]: r for r in plan()}
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    templates = (
        pd.read_csv(ROOT / "results/activity/mock.csv").groupby("sid").template.first()
    )
    for row in g.itertuples():
        t = lookup[templates[row.sid]]
        yield {
            **t,
            "sid": row.sid,
            "source": row.source,
            "original": t["sid"] == row.sid,
        }


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for i, _ in enumerate(pool.map(run, jobs()), 1):
            if i % 25 == 0:
                print(i, flush=True)
