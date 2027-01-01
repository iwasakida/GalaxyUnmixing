"""Reconstruct the Step 8 central maps without loading stellar origins."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from frontier_grid import DATA as GRID
from frontier_grid import (
    ERROR,
    FLOOR,
    FWHM,
    OBS,
    OLD,
    ROOT,
    STEP,
    TRACK,
    features,
    kernel,
    maps,
    read,
    snapshot,
)
from frontier_grid import OUT as FRONT

DATA = ROOT / "data/capacity"
OUT = ROOT / "results/capacity"


def render(stars, t, v, sid, snap):
    vel = stars["velocity_kms"][:, (v + 2) % 3]
    pix = np.floor(stars["xyz_kpc"][:, [v, (v + 1) % 3]] * 2 / STEP + 96).astype(int)
    keep = ((pix >= 0) & (pix < 192)).all(1)
    index = pix[keep, 0] + 192 * pix[keep, 1]
    src = np.array(
        [
            np.bincount(
                index, (stars["mass_msun"] * q)[keep], minlength=192**2
            ).reshape(192, 192)
            for q in (1, stars["age_gyr"], stars["metallicity"], vel, vel**2)
        ]
    )
    a = t["ssp"]
    h, w = a.shape[1:]
    cx, cy = float(t["cx"]), float(t["cy"])
    yy, xx = np.indices((h, w))
    x, y = (xx - cx) * STEP, (yy - cy) * STEP
    ok = (
        (a[1] > 0)
        & (a[19] > 0)
        & (a[6] > 0)
        & (a[7] <= 1)
        & (a[14] <= 100)
        & (a[16] <= 100)
        & np.isfinite(a[[20, 7, 10, 14, 16]]).all(0)
    )
    seg = a[1][ok].astype(int)
    err = np.maximum(FLOOR[:, None], a[[20, 7, 10, 14, 16]][:, ok])
    noise = np.random.default_rng([468, sid, snap, v]).normal(size=(5, seg.max() + 1))
    inside = np.hypot(x[ok], y[ok]) < 4
    select = ok & (np.hypot(x, y) < 4)
    iy, ix = yy[select] - int(cy) + 11, xx[select] - int(cx) + 11
    images = np.zeros((6, 5, 23, 23), dtype="f4")
    mask = np.zeros((23, 23), bool)
    mask[iy, ix] = True
    check = []
    for i, f in enumerate(FWHM):
        sigma = f / 2.35482 / STEP
        raw = (kernel(h, cy, sigma) @ src @ kernel(w, cx, sigma).T)[:, ok]
        _, signal, _, _, delta = maps(raw, seg, err, noise)
        images[i][:, iy, ix] = signal[:, inside]
        images[5][:, iy, ix] = delta[:, inside]
        check.append(
            features(
                (signal + ERROR[:, None, None] * delta)[..., inside],
                x[select],
                y[select],
            )
        )
    return images, mask, check


def get(row):
    sid = int(row["sid"])
    with h5py.File(ROOT / f"data/{row['source']}/raw/{sid}_tree.h5") as tree:
        _, stars, _ = snapshot(row, tree)
    choices = np.random.default_rng([467, sid]).choice(15, 3, replace=False)
    names = read(OLD / "templates.csv")
    return [
        render(
            stars,
            dict(np.load(OBS / f"raw/{names[j]['template']}.npz")),
            v,
            sid,
            int(row["snap"]),
        )
        for v, j in enumerate(choices)
    ]


if __name__ == "__main__":
    lookup = {(r["donor"], float(r["target"])): r for r in read(TRACK / "epochs.csv")}
    rows = [lookup[r["donor"], float(r["target"])] for r in read(FRONT / "index.csv")]
    with ProcessPoolExecutor(6) as pool:
        z = [q for res in pool.map(get, rows, chunksize=3) for q in res]
    images, mask, check = map(np.array, zip(*z))
    ref = np.load(GRID / "grid.npz")["features"].reshape(check.shape)
    print(images.shape, np.max(abs(ref - check)))
    np.testing.assert_allclose(check, ref, atol=1e-4, rtol=1e-5)
    np.savez_compressed(DATA / "maps.npz", images=images, mask=mask)
