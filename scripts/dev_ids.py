"""Prioritize large progenitors. Unread hosts always leave the star unassigned."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from dev import DEV, IDS
from source import RAW, get

folder = DEV / "raw"
scale = np.genfromtxt(RAW / "snapshots.csv", delimiter=",", names=True)["scale_factor"]


def fetch(job, folder=folder):
    snap, sid, count = job
    path = folder / "ids" / f"{snap}_{sid}.h5"
    try:
        get(f"{snap}/subhalos/{sid}/cutout.hdf5?stars=ParticleIDs", path)
        with h5py.File(path) as f:
            assert len(f["PartType4/ParticleIDs"]) == count
        return "ok"
    except (OSError, ValueError, AssertionError, KeyError) as exc:
        return f"{path.name} {type(exc).__name__}"


def queue(sid, frac, folder=folder):
    with (
        h5py.File(folder / f"{sid}_stars.h5") as g,
        h5py.File(folder / f"{sid}_tree.h5") as f,
    ):
        a = g["PartType4/GFM_StellarFormationTime"][:]
        needed = set(np.searchsorted(scale, a[a > 0]))
        counts = f["SubhaloLenType"][:, 4]
        return sorted(
            [
                (int(n), int(i), int(c))
                for n, i, c in zip(f["SnapNum"][:], f["SubfindID"][:], counts)
                if n in needed
                and n < 99
                and c > 0
                and c >= frac * counts[0]
                and not (folder / "ids" / f"{n}_{i}.h5").exists()
            ],
            key=lambda j: -j[2],
        )


if __name__ == "__main__":
    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        for sid in list(map(int, sys.argv[2:])) or IDS:
            jobs = queue(sid, float(sys.argv[1]))
            print("starting", sid, len(jobs), flush=True)
            for k, status in enumerate(pool.map(fetch, jobs), 1):
                if status != "ok" or k % 25 == 0 or k == len(jobs):
                    print(
                        sid, k, status, round(time.monotonic() - start, 1), flush=True
                    )
