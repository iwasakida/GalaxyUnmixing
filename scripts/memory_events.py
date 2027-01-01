"""Link each major contributor to the simultaneous stellar masses at its own peak."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/memory"
DATA = ROOT / "data/memory"
for folder in (OUT, DATA):
    folder.mkdir(parents=True, exist_ok=True)
TIME = np.genfromtxt(ROOT / "data/raw/snapshots.csv", delimiter=",", names=True)[
    "lookback_from_z0_gyr"
]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def peak(key, first, mass, snap, main):
    branch = []
    while key != -1:
        branch.append(key)
        key = first[key]
    node = max(branch, key=mass.get)
    t = snap[node]
    if t not in main or min(mass[node], main[t]) <= 0:
        return t, mass[node], main.get(t, np.nan), np.nan
    ratio = mass[node] / main[t]
    return t, mass[node], main[t], min(ratio, 1 / ratio)


def extract(i, src, r):
    with h5py.File(ROOT / f"data/{src}/raw/{i}_tree.h5") as f:
        ids = list(map(int, f["SubhaloID"][:]))
        assert int(f["SubfindID"][0]) == i
        first = dict(zip(ids, map(int, f["FirstProgenitorID"][:])))
        snap = dict(zip(ids, map(int, f["SnapNum"][:])))
        desc = dict(zip(ids, map(int, f["DescendantID"][:])))
        mass = dict(zip(ids, f["SubhaloMassType"][:, 4].astype(float) * 1e10 / 0.6774))
    main = {}
    trunk = set()
    node = ids[0]
    while node != -1:
        trunk.add(node)
        main[snap[node]] = mass[node]
        node = first[node]
    with h5py.File(ROOT / f"data/{src}/derived/maps_{i}.h5") as f:
        q = f["donor_fraction"][:]
        keys = f["donor_id"][:]
        times = f["merger_lookback_gyr"][:]
    assert np.sum(q >= 0.2) == 1 + int(r["y"])
    for j in np.flatnonzero(q >= 0.2):
        key = int(keys[j])
        assert desc[key] in trunk and key not in trunk
        lo, hi = TIME[snap[desc[key]]], TIME[snap[key]]
        assert np.allclose(times[j], [lo, hi]) and hi > lo
        t, m1, m0, mu = peak(key, first, mass, snap, main)
        yield {
            "sid": i,
            "source": src,
            "test": r["test"],
            "two": r["y"],
            "rank": j + 1,
            "donor": key,
            "q": q[j],
            "lo": lo,
            "hi": hi,
            "time": (lo + hi) / 2,
            "peak_snap": t,
            "secondary": m1,
            "primary": m0,
            "mu": mu,
            "logM": r["logM"],
            "logR": r["logR"],
        }


if __name__ == "__main__":
    cfg = json.loads((ROOT / "results/curve/frozen.json").read_text())
    groups = {
        i: g
        for k, g in [("old", "count"), ("new", "curve"), ("test", "size")]
        for i in cfg[k]
    }
    rows = read(ROOT / "results/ablation/split.csv")
    assert (
        list(groups) == [int(r["sid"]) for r in rows]
        and len({r["fof"] for r in rows}) == 220
    )
    events = [e for i, r in zip(groups, rows) for e in extract(i, groups[i], r)]
    save(OUT / "events.csv", events)
    for which in ["all", "first", "second", "last"]:
        pool = [
            r
            for r in events
            if which == "all"
            or (which == "first" and r["rank"] == 1)
            or (which == "second" and r["rank"] == 2)
            or (
                which == "last"
                and r["time"] == min(s["time"] for s in events if s["sid"] == r["sid"])
            )
        ]
        print(
            which,
            len(pool),
            sum(np.isnan(r["mu"]) for r in pool),
            sum(r["secondary"] > r["primary"] for r in pool),
        )
        print(
            np.histogram2d(
                [r["time"] for r in pool],
                [r["mu"] for r in pool],
                bins=[[0, 2, 4, 6, 8, 14], [0, 0.1, 0.25, 1.01]],
            )[0]
        )
