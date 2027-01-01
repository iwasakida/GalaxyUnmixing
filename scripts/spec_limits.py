"""Separate lower/upper stellar metallicity grid truncation on the same sightlines."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from spec_forward import DEST, ROOT, geometry, jobs, kernel


def evaluate(job):
    sid, source, templates = job
    with h5py.File(ROOT / f"data/{source}/derived/stars_{sid}.h5") as f:
        keep = f["inside_3rhalf"][:].astype(bool)
        xyz = f["xyz_kpc"][:][keep]
        m = f["mass_msun"][:][keep].astype(float)
        z = np.log10(f["metallicity"][:][keep].clip(1e-6) / 0.0142).astype(float)
    vals = np.array(
        [
            np.ones_like(z),
            z,
            z.clip(-1.71),
            np.minimum(z, 0.22),
            z.clip(-1.71, 0.22),
            np.minimum(z, 0.4),
            np.minimum(z, 0.6),
            z > 0.22,
        ]
    )
    rows = []
    for v, t in enumerate(templates):
        a, d, ok, h, kpc = geometry(t)
        pix = np.floor(xyz[:, [v, (v + 1) % 3]] * 4 / kpc + 96).astype(int)
        use = ((pix >= 0) & (pix < 192)).all(1)
        idx = pix[use, 0] + 192 * pix[use, 1]
        src = np.array(
            [
                np.bincount(idx, (m * q)[use], minlength=192**2).reshape(192, 192)
                for q in vals
            ]
        )
        sig = float(h["psf"]) / 0.5 / 2.35482
        raw = (
            kernel(len(d), float(h["cy"]), sig)
            @ src
            @ kernel(d.shape[1], float(h["cx"]), sig).T
        )[:, ok]
        seg = a[1, ok].astype(int)
        bins = np.array([np.bincount(seg, w) for w in raw])[:, seg]
        radii = d[ok]
        x = bins[1:] / bins[:1].clip(1e-30)
        inner = x[:, radii < 2].mean(1)
        outer = x[:, (radii >= 2) & (radii < 4)].mean(1)
        rows.append(
            {
                "sid": sid,
                "view": v,
                "high_core": inner[-1],
                "high_outer": outer[-1],
                **dict(
                    zip(
                        ["raw", "low", "high", "both", "cap40", "cap60"],
                        (inner - outer)[:-1],
                    )
                ),
            }
        )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        q = pd.DataFrame([r for group in pool.map(evaluate, jobs()) for r in group])
    d = pd.read_csv(DEST / "forward.csv")
    for stage, col in [("direct", "raw"), ("grid", "both")]:
        np.testing.assert_allclose(
            d.loc[d["mode"] == stage, "Z_contrast"], q[col], atol=2e-6
        )
    q.to_csv(DEST / "limits.csv", index=False)
    print(q.mean())
