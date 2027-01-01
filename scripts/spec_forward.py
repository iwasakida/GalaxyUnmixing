"""Project TNG stars into the Pipe3D segments, synthesize and refit optical spectra."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import h5py
import numpy as np
import pandas as pd
from grad_manga import DATA, OUT, ROOT, geometry, kernel
from scipy.optimize import nnls

DEST = ROOT / "results/spectra"
LIB = ROOT / "data/spectra/emiles.npz"


# Salpeter E-MILES, https://github.com/micappe/ppxf_data
@lru_cache
def library():
    with np.load(LIB) as a:
        mask = (a["lam"] >= 3800) & (a["lam"] < 7000)
        age = np.log10(a["ages"][:-1])
        z = a["metals"]
        # Per unit surviving stellar mass, bin 8 native 0.9 A pixels.
        spec = a["templates"][mask, :-1, :] / a["masses"][None, :-1, :]
        flux = spec[: len(spec) // 8 * 8].reshape(-1, 8, len(age) * len(z)).mean(1)
    labels = np.array(np.meshgrid(age, z, indexing="ij")).reshape(2, -1).T
    idx = (
        np.arange(len(labels))
        .reshape(len(age), -1)[[0, 4, 8, 12, 16, 19, 21, 23]]
        .ravel()
    )
    norm = flux[:, idx].mean(0)
    q, r = np.linalg.qr(flux[:, idx] / norm)
    return age, z, labels, flux, idx, norm, q, r


def bracket(grid, x):
    j = np.searchsorted(grid, x).clip(1, len(grid) - 1)
    w = ((x - grid[j - 1]) / (grid[j] - grid[j - 1])).clip(0, 1)
    return [(j - 1, 1 - w), (j, w)]


def refit(spectrum):
    _, _, labels, _, idx, norm, q, r = library()
    y = spectrum @ q
    weights = np.array([nnls(r, b, maxiter=1000)[0] for b in y]) / norm
    return (weights @ labels[idx]) / weights.sum(1, keepdims=True)


def simulate(row):
    sid, source, templates = row
    ages, metals, labels, flux, *_ = library()
    with h5py.File(ROOT / f"data/{source}/derived/stars_{sid}.h5") as f:
        use = f["inside_3rhalf"][:].astype(bool)
        xyz = f["xyz_kpc"][:][use]
        m = f["mass_msun"][:][use].astype(float)
        age = np.log10(f["age_gyr"][:][use].clip(0.001))
        z = np.log10(f["metallicity"][:][use].clip(1e-6) / 0.0142)
    pieces = [
        (i * len(metals) + j, m * wi * wj)
        for i, wi in bracket(ages, age)
        for j, wj in bracket(metals, z)
    ]
    records = []
    for v, t in enumerate(templates):
        a, d, ok, h, kpc = geometry(t)
        cut = ok & (d < 4)
        ids, inv = np.unique(a[1, cut].astype(int), return_inverse=True)
        yy, xx = np.where(ok & np.isin(a[1], ids))
        group = np.searchsorted(ids, a[1, yy, xx])
        sig = float(h["psf"]) / 0.5 / 2.35482
        ky = kernel(len(d), float(h["cy"]), sig)
        kx = kernel(d.shape[1], float(h["cx"]), sig)
        pix = np.floor(xyz[:, [v, (v + 1) % 3]] * 4 / kpc + 96).astype(int)
        keep = ((pix >= 0) & (pix < 192)).all(1)
        ix, iy = pix[keep].T
        active = (kx[xx].max(0)[ix] > 1e-13) & (ky[yy].max(0)[iy] > 1e-13)
        sel = np.flatnonzero(keep)[active]
        cell, ind = np.unique(iy[active] * 192 + ix[active], return_inverse=True)
        # One column per occupied source pixel. Sum over full observed segments.
        mat = ky[yy[:, None], cell // 192] * kx[xx[:, None], cell % 192]
        proj = np.zeros((len(ids), len(cell)))
        np.add.at(proj, group, mat)
        raw = proj @ np.stack(
            [np.bincount(ind, weights=w[sel]) for w in (m, m * age, m * z)], 1
        )
        mass = np.zeros((len(cell), len(labels)))
        for j, w in pieces:
            np.add.at(mass, (ind, j[sel]), w[sel])
        mix = proj @ mass
        np.testing.assert_allclose(mix.sum(1), raw[:, 0], rtol=2e-6)
        mix /= mix.sum(1, keepdims=True)
        spectrum = mix @ flux.T
        spectrum /= spectrum.mean(1, keepdims=True)
        noise = np.random.default_rng([1601, int(sid), v]).normal(size=spectrum.shape)
        inner = d[cut] < 2

        def record(mode, x, inv=inv, inner=inner, v=v, t=t, ids=ids):
            val = x[inv]
            u = val[inner].mean(0) - val[~inner].mean(0)
            records.append(
                {
                    "sid": sid,
                    "view": v,
                    "template": t["plateifu"],
                    "mode": mode,
                    "age_contrast": u[0],
                    "Z_contrast": u[1],
                    "segments": len(ids),
                }
            )

        record("direct", raw[:, 1:] / raw[:, :1])
        record("grid", mix @ labels)
        for sn in [np.inf, 50, 20]:
            record("clean" if sn == np.inf else f"sn{sn}", refit(spectrum + noise / sn))
    return records


def jobs():
    obs = (
        pd.read_csv(OUT / "radial_catalog.csv")
        .set_index("plateifu", drop=False)
        .to_dict("index")
    )
    src = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    q = pd.read_csv(DATA / "projected.csv").query("noise=='floor'")
    assert np.array_equal(q.sid, np.repeat(src.sid, 3)) and np.array_equal(
        q.view, np.tile(range(3), len(src))
    )
    return [
        (r.sid, r.source, [obs[t] for t in q.template.iloc[3 * i : 3 * i + 3]])
        for i, r in enumerate(src.itertuples())
    ]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = []
        for i, block in enumerate(pool.map(simulate, jobs()), 1):
            rows.extend(block)
            if i % 50 == 0:
                print(i, flush=True)
    frame = pd.DataFrame(rows)
    assert np.isfinite(frame[["age_contrast", "Z_contrast"]]).all().all()
    frame.to_csv(DEST / "forward.csv", index=False)
