import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from source import RAW, get


def fetch(job):
    snap, sid, count = job
    path = RAW / "ids" / f"{snap}_{sid}.h5"
    try:
        get(f"{snap}/subhalos/{sid}/cutout.hdf5?stars=ParticleIDs", path)
        with h5py.File(path) as f:
            assert len(f["PartType4/ParticleIDs"]) == count
        return "ok"
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        return (
            str(path.name)
            + " "
            + type(exc).__name__
            + (" " + str(exc) if isinstance(exc, ValueError) else "")
        )


scale = np.genfromtxt(RAW / "snapshots.csv", delimiter=",", names=True)["scale_factor"]
jobs = []
(RAW / "ids").mkdir(exist_ok=True)
for sid in (542816, 214458):
    with (
        h5py.File(RAW / f"{sid}_stars.h5") as g,
        h5py.File(RAW / f"{sid}_tree.h5") as f,
    ):
        a = g["PartType4/GFM_StellarFormationTime"][:]
        needed = set(np.searchsorted(scale, a[a > 0]))
        jobs.extend(
            (int(n), int(i), int(c))
            for n, i, c in zip(
                f["SnapNum"][:], f["SubfindID"][:], f["SubhaloLenType"][:, 4]
            )
            if n in needed and n < 99 and c > 0
        )
jobs = sorted(set(jobs), key=lambda j: -j[2])
start = time.monotonic()
print(len(jobs), flush=True)
failed = 0
with ThreadPoolExecutor(5) as pool:
    for k, status in enumerate(pool.map(fetch, jobs), 1):
        failed += int(status != "ok")
        if status != "ok" or k % 25 == 0 or k == len(jobs):
            print(k, status, round(time.monotonic() - start, 2), flush=True)

if failed:
    raise SystemExit(f"{failed} cutouts failed; rerun to retry missing files")
