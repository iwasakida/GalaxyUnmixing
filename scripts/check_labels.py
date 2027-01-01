"""Audit saved labels against raw descendant links and ID lists, independently of sibling traversal."""

import csv
import json

import h5py
import numpy as np
from source import RAW, ROOT


def verify(sid):
    with h5py.File(ROOT / f"data/derived/origins_{sid}.h5") as f:
        data = {k: f[k][:] for k in f}
    with h5py.File(RAW / f"{sid}_tree.h5") as f:
        node, desc, first, snap, subfind = [
            f[k][:]
            for k in (
                "SubhaloID",
                "DescendantID",
                "FirstProgenitorID",
                "SnapNum",
                "SubfindID",
            )
        ]
    index = {int(key): i for i, key in enumerate(node)}
    trunk = set()
    current = node[0]
    while current != -1:
        trunk.add(current)
        current = first[index[current]]
    scale = np.genfromtxt(RAW / "snapshots.csv", names=True, delimiter=",")[
        "scale_factor"
    ]
    assert np.all(data["a_form"] <= scale[data["first_snap"]])
    assert np.all(data["a_form"] > scale[data["first_snap"] - 1])
    checked = 0
    for key in np.unique(data["host_node"]):
        select = data["host_node"] == key
        if key == -1:
            assert np.all(data["origin"][select] == b"unknown")
            continue
        n = index[key]
        assert np.all(data["first_snap"][select] == snap[n])
        assert np.all(data["host_subfind"][select] == subfind[n])
        path = (
            RAW / f"{sid}_stars.h5"
            if snap[n] == 99
            else RAW / "ids" / f"{snap[n]}_{subfind[n]}.h5"
        )
        with h5py.File(path) as f:
            particles = set(f["PartType4/ParticleIDs"][:].tolist())
        assert all(int(i) in particles for i in data["particle_id"][select])
        last = -1
        while key not in trunk:
            last = key
            key = desc[index[key]]
        assert np.all(data["donor_id"][select] == last)
        assert np.all(data["origin"][select] == (b"main" if last == -1 else b"donor"))
        checked += int(select.sum())
    assigned = data["origin"] == b"donor"
    assert np.all(
        data["merger_recent_gyr"][assigned] < data["merger_old_gyr"][assigned]
    )
    assert np.all(data["merger_old_gyr"][assigned] <= data["age_gyr"][assigned] + 1e-6)
    with (ROOT / "results/origin_audit.csv").open() as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if int(r["sid"]) == sid and r["scope"] == "all"
        )
    assert int(row["main_n"]) + int(row["donor_n"]) == checked
    return {
        "sid": sid,
        "verified_ids": checked,
        "unmatched": len(assigned) - checked,
        "closure_pass": float(row["closure_error"]) <= 1e-6,
        "unknown_pass": float(row["unknown_fraction"]) <= 0.05,
        "assembly_pass": abs(float(row["delta_pp"])) <= 5,
    }


if __name__ == "__main__":
    checks = [verify(sid) for sid in (542816, 214458)]
    print(checks)
    (ROOT / "results/verification.json").write_text(json.dumps(checks, indent=2))
