"""Route the existing maps, membership and validation routines to a separate sample."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from lineage import load_tree, partition
from screen import CANDIDATES, OUT
from screen import HOME_COUNT as base
from source import get

raw = base / "raw"
derived = base / "derived"
split = {int(r["sid"]): r["split_or_exclusion"] for r in CANDIDATES}
catalog = json.loads((raw / "catalog.json").read_text())


def physical(sid):
    s = catalog[str(sid)]
    m = s["StellarMassTotal"]
    d = s["StellarMassFromCompletedMergers"]
    return {
        "sid": sid,
        "split": split[sid],
        "logm": np.log10(m * 1e10 / 0.6774),
        "logd": np.log10(max(d, 1e-10) * 1e10 / 0.6774),
        "frac": d / m,
        "external": 1 - (s["StellarMassInSitu"] + d) / m,
        "major": s["StellarMassFromCompletedMergersMajor"] / max(d, 1e-10),
        "top": s["StellarMassFromCompletedMergersMajorMinor"] / max(d, 1e-10),
    }


def save(name, rows):
    path = OUT / name
    with path.with_suffix(".tmp").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def fetch_root(job):
    sid, kind = job
    suffix = {
        "tree.h5": "sublink_gal/full.hdf5",
        "stars.h5": "cutout.hdf5?stars=ParticleIDs,Coordinates,Masses,GFM_StellarFormationTime,GFM_Metallicity,Velocities",
        "info.json": "",
    }
    target = raw / f"{sid}_{kind}"
    for _ in range(3):
        try:
            get(f"99/subhalos/{sid}/" + suffix[kind], target)
            return
        except (OSError, ValueError):
            continue
    raise RuntimeError(target.name)


def tree_proxy(sid):
    with h5py.File(raw / f"{sid}_tree.h5") as f:
        nodes = load_tree(f)
        owners = partition(nodes, int(f["SubhaloID"][0]))
        peaks = {}
        for key, m in zip(f["SubhaloID"][:], f["SubhaloMassType"][:, 4]):
            d = owners[key]
            if d >= 0 and m > 0 and (d not in peaks or peaks[d][0] < m):
                peaks[d] = (float(m), key)
        ordered = sorted(peaks.values(), reverse=True)
        values = np.array([r[0] for r in ordered] + [0, 0, 0])
        return values / max(values.sum(), 1e-12), [nodes[k] for m, k in ordered[:4]]


if __name__ == "__main__":
    rows = [physical(i) for i in split]
    for r in rows:
        r["priority"] = (
            r["top"]
            - 0.5 * abs(r["frac"] - 0.35)
            - 0.15 * abs(r["logm"] - 10.94)
            - r["external"]
        )
    save("candidates.csv", rows)
    chosen = []
    for part, limit in [("train", 35), ("validation", 18), ("test", 18)]:
        pool = sorted(
            [
                r
                for r in rows
                if r["split"] == part
                and r["external"] < 0.024
                and 0.16 < r["frac"] < 0.62
            ],
            key=lambda r: -r["priority"],
        )
        a = [r for r in pool if 0.24 < r["major"] < 0.77]
        b = [r for r in pool if r["major"] >= 0.77]
        print(part, len(pool), len(a), len(b), flush=True)
        chosen.extend(a[:limit] + b[:limit])
    save("trees.csv", chosen)
    with ThreadPoolExecutor(7) as workers:
        for i, result in enumerate(
            workers.map(fetch_root, [(r["sid"], "tree.h5") for r in chosen])
        ):
            if i % 5 == 0:
                print(i + 1, len(chosen), flush=True)
