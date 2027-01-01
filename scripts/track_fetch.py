"""Schedule the same remnant's post-coalescence snapshots on its descendant chain."""

from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np
from memory_events import ROOT, TIME, read, save
from source import get

DATA = ROOT / "data/track"
RAW = DATA / "raw"
OUT = ROOT / "results/track"
for p in [RAW, OUT]:
    p.mkdir(exist_ok=True, parents=True)
GRID = (0, 0.3, 0.6, 1, 2, 4, 6, 8, 0.15, 1.5, 3)


def schedule(e):
    sid = int(e["sid"])
    with h5py.File(ROOT / f"data/{e['source']}/raw/{sid}_tree.h5") as f:
        idx = {int(k): j for j, k in enumerate(f["SubhaloID"][:])}
        desc = f["DescendantID"][:]
        snap = f["SnapNum"][:]
        sub = f["SubfindID"][:]
        count = f["SubhaloLenType"][:, 4]
        key = int(desc[idx[int(e["donor"])]])
        branch = []
        while key != -1:
            j = idx[key]
            branch.append(j)
            key = int(desc[j])
        assert branch[-1] == 0 and sub[0] == sid
        lb = TIME[snap[branch]]
        assert np.isclose(lb[0], float(e["lo"])) and np.all(np.diff(lb) < 0)
        used = set()
        for target in GRID:
            if target > lb[0]:
                continue
            t = lb[0] - lb
            k = int(np.argmin(abs(t - target)))
            j = branch[k]
            if j in used:
                continue
            used.add(j)
            yield {
                **e,
                "target": target,
                "elapsed": t[k],
                "snap": int(snap[j]),
                "sub": int(sub[j]),
                "row": j,
                "particles": int(count[j]),
            }


def path(r):
    if int(r["snap"]) == 99:
        return ROOT / f"data/{r['source']}/raw/{r['sid']}_stars.h5"
    return RAW / f"{r['snap']}_{r['sub']}.h5"


def fetch(r):
    url = f"{r['snap']}/subhalos/{r['sub']}/cutout.hdf5?stars=ParticleIDs,Coordinates,Masses,GFM_StellarFormationTime,GFM_Metallicity,Velocities"
    for attempt in range(3):
        try:
            get(url, path(r))
            with h5py.File(path(r)) as f:
                a = f["Header"].attrs
                assert a["SnapshotNumber"] == int(r["snap"]) and a["CutoutID"] == int(
                    r["sub"]
                )
                assert len(f["PartType4/ParticleIDs"]) == int(r["particles"])
            return
        except (ValueError, OSError):
            if attempt == 2:
                raise


if __name__ == "__main__":
    pool = [
        e
        for e in read(ROOT / "results/memory/events.csv")
        if float(e["lo"]) >= 4 and np.isfinite(float(e["mu"]))
    ]
    rows = [r for e in pool for r in schedule(e)]
    save(OUT / "epochs.csv", rows)
    jobs = {path(r): r for r in rows}
    print(
        len(pool),
        len(rows),
        len(jobs),
        sum(r["particles"] for r in jobs.values()),
        flush=True,
    )
    failed = []
    with ThreadPoolExecutor(7) as workers:
        queue = {workers.submit(fetch, r): p for p, r in jobs.items()}
        for i, job in enumerate(as_completed(queue), 1):
            if job.exception():
                failed.append(queue[job].name)
                print("FAIL", failed[-1], type(job.exception()).__name__, flush=True)
            if i % 25 == 0:
                print(i, len(jobs), flush=True)
    assert not failed, failed
