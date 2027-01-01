"""Pre-coalescence main branches and independent MaNGA Pipe3D SSP sample."""

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from source import get
from track_fetch import ROOT, TIME, read, save
from track_measure import SCALE, inventory

DATA = ROOT / "data/gradients"
OUT = ROOT / "results/gradients"


def plan():
    selected = {r["donor"] for r in read(ROOT / "results/dynamics/epochs.csv")}
    for r in read(ROOT / "results/track/epochs.csv"):
        if r["donor"] not in selected or float(r["target"]) != 0:
            continue
        with h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as f:
            ids = {int(v): i for i, v in enumerate(f["SubhaloID"][:])}
            first = f["FirstProgenitorID"][:]
            snap = f["SnapNum"][:]

            def chain(j, ids=ids, first=first):
                while j is not None:
                    yield j
                    j = ids.get(int(first[j]))

            trunk = {snap[j]: j for j in chain(int(r["row"]))}
            t = int(r["peak_snap"])
            side = next(j for j in chain(ids[int(r["donor"])]) if snap[j] == t)
            pri = trunk[t]
            pair = []
            for k in ["SubhaloMassInRadType", "SubhaloMassType"]:
                m = f[k][sorted([pri, side])].sum(0)
                pair.append(float(m[0] / (m[0] + m[4])))
            j = min(
                trunk.values(), key=lambda a: abs(TIME[snap[a]] - float(r["lo"]) - 0.6)
            )
            yield {
                **r,
                "snap": int(snap[j]),
                "row": j,
                "target": -0.6,
                "particles": int(f["SubhaloLenType"][j, 4]),
                "sub": int(f["SubfindID"][j]),
                "elapsed": float(r["lo"]) - TIME[snap[j]],
                "gas": pair[0],
                "gas_total": pair[1],
                "sfr_pre": float(f["SubhaloSFRinRad"][j]),
            }


def pre(r):
    dest = DATA / f"pre/{r['donor']}.npz"
    if dest.exists():
        return
    url = f"{r['snap']}/subhalos/{r['sub']}/cutout.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime,GFM_Metallicity"
    old = ROOT / f"data/track/raw/{r['snap']}_{r['sub']}.h5"
    with tempfile.TemporaryDirectory() as td:
        p = old if old.exists() else Path(td) / "part.h5"
        get(url, p)
        with (
            h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as f,
            h5py.File(p) as g,
        ):
            j = int(r["row"])
            hdr = g["Header"].attrs
            assert hdr["SnapshotNumber"] == int(r["snap"]) and hdr["CutoutID"] == int(
                r["sub"]
            )
            a, h, box = map(float, [hdr["Time"], hdr["HubbleParam"], hdr["BoxSize"]])
            assert np.isclose(a, SCALE[int(r["snap"])])
            q = g["PartType4"]
            birth = q["GFM_StellarFormationTime"][:].astype(float)
            m = q["Masses"][:].astype(float)
            assert np.isclose(m[birth > 0].sum(), f["SubhaloMassType"][j, 4], rtol=1e-4)
            xyz = q["Coordinates"][:].astype(float) - f["SubhaloPos"][j]
            radius = float(f["SubhaloHalfmassRadType"][j, 4]) * a / h
            rad = np.linalg.norm((xyz + box / 2) % box - box / 2, axis=1) * a / h
            sel = (birth > 0) & (rad <= 3 * radius)
            cosmo = (hdr["Omega0"], hdr["OmegaLambda"], h)
            age = inventory.age_at(a, *cosmo) - inventory.age_at(
                np.minimum(a, birth[sel]), *cosmo
            )
            np.savez_compressed(
                dest,
                r=rad[sel].astype("f4"),
                half=radius,
                m=(m[sel] * 1e10 / h).astype("f4"),
                age=age.astype("f4"),
                Z=q["GFM_Metallicity"][:][sel],
            )


def manga():
    import pandas as pd

    d = pd.read_parquet(
        ROOT.parent
        / "MergerTreeInfoLimit/data/derived/manga_cascaded_5k/manga_5k_ok.parquet"
    )
    exclude = {r["template"] for r in read(ROOT / "results/observing/templates.csv")}
    d = d[
        d.z.between(0.028, 0.046)
        & d.log_mstar.between(10.38, 11.4)
        & d.plateifu.str.contains("-127")
        & ~d.plateifu.isin(exclude)
    ]
    assert d.plateifu.is_unique
    return d[["plateifu", "ra", "dec", "z", "log_mstar", "re_arcsec"]].to_dict(
        "records"
    )


def ssp(r):
    import obs_templates

    obs_templates.DATA = DATA / "ssp"
    return obs_templates.fetch(r["plateifu"].split("-"))


if __name__ == "__main__":
    kind = sys.argv[1]
    (DATA / "ssp/raw").mkdir(parents=True, exist_ok=True)
    (DATA / "pre").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(plan()) if kind == "pre" else manga()
    save(OUT / f"{kind}.csv", rows)
    print(len(rows), flush=True)
    with ThreadPoolExecutor(6) as pool:
        jobs = {
            pool.submit(pre if kind == "pre" else ssp, r): i for i, r in enumerate(rows)
        }
        bad = []
        for j, f in enumerate(as_completed(jobs)):
            if f.exception():
                bad.append(jobs[f])
                print("failed", jobs[f], type(f.exception()).__name__, flush=True)
            if j % 25 == 0:
                print(j, flush=True)
    print("missing", bad)
