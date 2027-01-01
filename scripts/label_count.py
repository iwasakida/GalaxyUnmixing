"""Resolve memberships on new galaxies; use the same aperture, projection and selection as the pilot."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module

import h5py
import numpy as np
from count_data import OUT, catalog, derived, fetch_root, raw, split
from dev_ids import fetch, queue
from dev_labels import assign

maps = import_module("04_maps")


def retrieve(job):
    for _ in range(4):
        status = fetch(job, raw)
        if status == "ok":
            return
    raise RuntimeError(status)


def resolve(sid, pool, extra=0):
    for kind in ["tree.h5", "info.json", "stars.h5"]:
        fetch_root((sid, kind))
    pending = queue(sid, 0, raw)
    remaining = None
    left = np.zeros(100, dtype=int)
    for i in range(15):
        if remaining is None:
            batch = (
                pending[:extra]
                if extra
                else [j for j in pending if j[2] >= 0.008 * pending[0][2]]
            )
        else:
            batch = [j for j in pending if left[j[0]]][
                : min(100, max(20, int((remaining - 0.045) * 1700)))
            ]
        if batch:
            list(pool.map(retrieve, batch))
            used = set(batch)
            pending = [j for j in pending if j not in used]
        assign(sid, raw, derived, OUT)
        with (
            h5py.File(derived / f"stars_{sid}.h5") as f,
            h5py.File(derived / f"origins_{sid}.h5") as o,
        ):
            mass = f["mass_msun"][:]
            keep = f["inside_3rhalf"][:]
            unknown = o["host_node"][:] == -1
            left = np.bincount(f["first_snap"][:][unknown], minlength=100)
            remaining = max(
                mass[unknown].sum() / mass.sum(),
                mass[unknown & keep].sum() / mass[keep].sum(),
            )
        if remaining <= 0.05 or not batch:
            break
    record = maps.make(sid, catalog[str(sid)], derived)
    record["split"] = split[sid]
    record["rhalf"] = json.loads((OUT / f"check_{sid}.json").read_text())["rhalf_kpc"]
    output = OUT / f"label_{sid}.json"
    output.with_suffix(".tmp").write_text(
        json.dumps(record, default=lambda v: v.item(), indent=2)
    )
    output.with_suffix(".tmp").replace(output)
    print(
        "FINAL",
        sid,
        record["decision"],
        np.log10(record["M"]),
        np.log10(record["D"]),
        flush=True,
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(7) as pool:
        for sid in map(int, sys.argv[1:]):
            if not (OUT / f"label_{sid}.json").exists():
                print("start", sid, time.time(), flush=True)
                resolve(sid, pool)
