"""Aperture contrasts on observed maps and matched forward simulations."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from frontier_grid import FLOOR, kernel
from grad_fetch import DATA, OUT, ROOT, read
from scipy.integrate import quad

FIELDS = ["density", "age", "Z"]
COLS = [f"{f}_{k}" for f in FIELDS for k in ["contrast", "spread", "scatter"]]


def geometry(r):
    z = float(r["z"])
    kpc = (
        299792.458
        / 70
        * 1000
        / (1 + z)
        * quad(lambda x: 1 / np.sqrt(0.3 * (1 + x) ** 3 + 0.7), 0, z)[0]
        / 206264.806
    )
    t = dict(np.load(DATA / f"ssp/raw/{r['plateifu']}.npz"))
    a = t["ssp"]
    yy, xx = np.indices(a.shape[1:])
    d = np.hypot(xx - t["cx"], yy - t["cy"]) * 0.5 * kpc
    ok = (
        (a[1] > 0)
        & (a[19] > 0)
        & (a[6] > 0)
        & (a[7] <= 1)
        & (a[14] <= 100)
        & (a[16] <= 100)
        & np.isfinite(a[[19, 6, 9, 20, 7, 10, 14, 16]]).all(0)
    )
    return a, d, ok, t, kpc


def summarize(v, d):
    inner = d < 2
    rings = (d / 0.5).astype(int)
    residual = v.copy()
    for b in np.unique(rings):
        m = rings == b
        residual[:, m] -= v[:, m].mean(1, keepdims=True)
    return np.stack(
        [v[:, inner].mean(1) - v[:, ~inner].mean(1), v.std(1), residual.std(1)], axis=1
    ).ravel()


def observe(r):
    a, d, ok, t, kpc = geometry(r)
    use = ok & (d < 4)
    inner = (use & (d < 2)).sum() / (d < 2).sum()
    outer = (use & (d >= 2)).sum() / ((d >= 2) & (d < 4)).sum()
    n = len(np.unique(a[1, use]))
    q = min(inner, outer) >= 0.8 and n >= 8
    values = (
        summarize(a[[19, 6, 9]][:, use].astype(float), d[use])
        if q
        else np.full(9, np.nan)
    )
    return {
        **r,
        "kpc_arcsec": kpc,
        "fwhm": kpc * float(t["psf"]),
        "core_cov": inner,
        "outer_cov": outer,
        "segments": n,
        "quality": int(q),
        **dict(zip(COLS, values)),
    }


def simulate(args):
    row, templates = args
    sid = int(row["sid"])
    with h5py.File(ROOT / f"data/{row['source']}/derived/stars_{sid}.h5") as f:
        use = f["inside_3rhalf"][:].astype(bool)
        xyz = f["xyz_kpc"][:][use]
        mass = f["mass_msun"][:][use]
        age = np.log10(f["age_gyr"][:][use].clip(0.001))
        metal = np.log10(f["metallicity"][:][use].clip(1e-6))
    records = []
    for v, template in enumerate(templates):
        a, d, ok, t, kpc = geometry(template)
        pix = np.floor(xyz[:, [v, (v + 1) % 3]] * 4 / kpc + 96).astype(int)
        take = ((pix >= 0) & (pix < 192)).all(1)
        idx = pix[take, 0] + 192 * pix[take, 1]
        src = np.array(
            [
                np.bincount(idx, (mass * q)[take], minlength=192**2).reshape(192, 192)
                for q in (1, age, metal)
            ]
        )
        sig = float(t["psf"]) / 0.5 / 2.35482
        raw = (
            kernel(d.shape[0], float(t["cy"]), sig)
            @ src
            @ kernel(d.shape[1], float(t["cx"]), sig).T
        )[:, ok]
        seg = a[1, ok].astype(int)
        bins = np.array([np.bincount(seg, w) for w in raw])[:, seg]
        signal = np.vstack(
            [np.log10(raw[0].clip(1e-20)), bins[1:] / bins[0].clip(1e-20)]
        )
        errors = a[[20, 7, 10]][:, ok]
        delta = np.random.default_rng([475, sid, v]).normal(size=(3, seg.max() + 1))[
            :, seg
        ]
        cut = d[ok] < 4
        for name, noise in [
            ("catalog", errors),
            ("floor", np.maximum(errors, FLOOR[:3, None])),
        ]:
            values = summarize((signal + noise * delta)[:, cut], d[ok][cut])
            records.append(
                {
                    "sid": sid,
                    "view": v,
                    "template": template["plateifu"],
                    "noise": name,
                    **dict(zip(COLS, values)),
                }
            )
    return records


if __name__ == "__main__":
    target = pd.DataFrame([observe(r) for r in read(OUT / "manga.csv")])
    from astropy import units
    from astropy.coordinates import SkyCoord

    sky = SkyCoord(target.ra.astype(float), target.dec.astype(float), unit="deg")
    ii, jj, _, _ = sky.search_around_sky(sky, 3 * units.arcsec)
    target["repeat_of"] = ""
    for i, j in zip(ii, jj):
        if i < j:
            keep, drop = sorted(
                [i, j],
                key=lambda k: (
                    -target.loc[k, "quality"],
                    target.loc[k, "fwhm"],
                    target.loc[k, "plateifu"],
                ),
            )
            target.loc[drop, "quality"] = 0
            target.loc[drop, "repeat_of"] = target.loc[keep, "plateifu"]
    target.to_csv(OUT / "observed.csv", index=False)
    t = target[target.quality == 1].to_dict("records")
    print(len(t), flush=True)
    src = read(ROOT / "results/detection/galaxies.csv")
    jobs = [
        (
            s,
            [
                t[j]
                for j in np.random.default_rng([476, int(s["sid"])]).choice(
                    len(t), 3, replace=False
                )
            ],
        )
        for s in src
    ]
    with ProcessPoolExecutor(6) as p:
        rows = [r for g in p.map(simulate, jobs, chunksize=4) for r in g]
    pd.DataFrame(rows).to_csv(DATA / "projected.csv", index=False)
