"""Repeat Step 17 for the full detection sample and project recent stellar mass."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd
from activity_fetch import OUT, ROOT, plan
from common_fetch import RES, SAVE, geometry
from common_fit import GOOD, W, dn, fit, kernel, mock, vac_to_air


def recent(r):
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
        age = f["age_gyr"][:]
        use = f["inside_3rhalf"][:].astype(bool) & (age <= 0.1)
        xyz = f["xyz_kpc"][:][use]
        m = f["mass_msun"][:][use].astype(float)
        age = age[use]
    out = []
    for v in range(3):
        pix = np.floor(xyz[:, [v, (v + 1) % 3]] * 4 / kpc + 96).astype(int)
        take = ((pix >= 0) & (pix < 192)).all(1)
        x, y = pix[take].T
        weight = m[take] * response[:, y, x]
        out.append(
            {
                f"sfr{t}_{j}": w[age[take] <= t / 1000].sum() / (t * 1.0e6)
                for j, w in enumerate(weight)
                for t in [10, 30, 100]
            }
        )
    return out


def run(r):
    sid = r["sid"]
    pid = r["plateifu"]
    rec = recent(r)
    if r["reuse"]:
        q = pd.read_csv(RES / f"{pid}.csv").query(
            "kind=='mock' and degree==6 and ages==8"
        )
        assert len(q) == 6 and q.sid.eq(sid).all()
    else:
        with np.load(SAVE / f"{pid}.npz") as obs:
            wave = vac_to_air(obs["wave"] / (1 + r["z"]))
            real = np.array([np.interp(W, wave, x) for x in obs["flux"]])
            mask = np.array([np.interp(W, wave, c) > 0.98 for c in obs["coverage"]])
        sims = mock(r)
        rows = []
        for k in range(2):
            good = mask[k] & GOOD & np.isfinite(real[k]) & (real[k] > 0)
            y = real[k] / np.median(real[k, good])
            noise = np.median(abs(np.diff(y, 2)[good[1:-1]])) / 0.67449 / np.sqrt(6)
            rng = np.random.default_rng([1702, sid, k])
            for v, rings in enumerate(sims):
                signal = rings[k][0] + noise * rng.normal(size=len(W))
                a, z, l, _, _, _, status = fit(signal, good, 6)
                assert status > 0
                rows.append(
                    {
                        "view": v,
                        "ring": k,
                        "age": a,
                        "Z": z,
                        "light": l,
                        "dn": dn(signal),
                    }
                )
        q = pd.DataFrame(rows)
    features = ["age", "Z", "light", "dn"]
    delta = (
        q.query("ring==0").set_index("view")[features]
        - q.query("ring==1").set_index("view")[features]
    )
    return [
        {"sid": sid, "template": pid, "view": v, **delta.loc[v].to_dict(), **rec[v]}
        for v in range(3)
    ]


if __name__ == "__main__":
    sample = plan()
    lookup = {r["sid"]: r for r in sample}
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    jobs = []
    for row in g.itertuples():
        sid = row.sid
        t = (
            lookup[sid]
            if sid in lookup
            else sample[np.random.default_rng([1801, sid]).integers(len(sample))]
        )
        jobs.append({**t, "sid": sid, "source": row.source, "reuse": sid in lookup})
    with ProcessPoolExecutor(5) as pool:
        records = [a for result in pool.map(run, jobs) for a in result]
    df = pd.DataFrame(records)
    old = pd.read_csv(ROOT / "data/gradients/projected.csv").query("noise=='floor'")
    df = df.merge(
        old[["sid", "view", "density_contrast"]],
        on=["sid", "view"],
        validate="one_to_one",
    )
    assert np.array_equal(df.sid, np.repeat(g.sid, 3))
    df.to_csv(OUT / "mock.csv", index=False)
