"""Reduce unassigned mass using smaller ancestors at unresolved epochs."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from dev_ids import fetch, queue
from dev_labels import IDS, assign, derived, raw


def unresolved(sid):
    with (
        h5py.File(derived / f"stars_{sid}.h5") as f,
        h5py.File(derived / f"origins_{sid}.h5") as o,
    ):
        unknown = o["host_node"][:] == -1
        donor = o["donor_id"][:] != -1
        inside = f["inside_3rhalf"][:]
        m = f["mass_msun"][:]
        first = f["first_snap"][:]
    ref = json.loads((raw / "assembly.json").read_text())[str(sid)]
    diff = (
        ref["StellarMassFromCompletedMergers"] / ref["StellarMassTotal"]
        - m[donor].sum() / m.sum()
    )
    frac = m[unknown].sum() / m.sum()
    inner = m[inside & unknown].sum() / m[inside].sum()
    print(sid, "remaining", round(frac, 5), round(inner, 5), round(diff, 5), flush=True)
    insitu = json.loads((raw / "in_situ.json").read_text())[str(sid)][
        "StellarMassInSitu"
    ]
    outside = (
        1 - (insitu + ref["StellarMassFromCompletedMergers"]) / ref["StellarMassTotal"]
    )
    # Outside-tree stars cannot be recovered by reading additional in-tree hosts.
    # The original global exclusion criterion still applies to these galaxies.
    actionable = max(0, frac - outside) if outside > 0.05 else frac
    return max(actionable, inner, abs(diff)), np.bincount(first[unknown], minlength=100)


def improve(sid, pool):
    assign(sid)
    for step in range(15):
        worst, left = unresolved(sid)
        if worst <= 0.05:
            break
        pending = [j for j in queue(sid, 0) if left[j[0]]]
        if not pending:
            break
        batch = pending[: min(100, max(20, int((worst - 0.05) * 1600)))]
        for status in pool.map(fetch, batch):
            if status != "ok":
                print("failed", status, flush=True)
        assign(sid)


if __name__ == "__main__":
    start = time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        for sid in list(map(int, sys.argv[1:])) or IDS:
            for status in pool.map(fetch, queue(sid, 0.01)):
                if status != "ok":
                    raise RuntimeError(status)
            improve(sid, pool)
            print("done", sid, round(time.monotonic() - start, 1), flush=True)
