"""Freeze the mass-stratified, one-central-per-FoF selection before tracing stars."""

import csv
import json

import h5py
import numpy as np
from source import ROOT


def read(field):
    group = "Group" if field.startswith("Group") else "Subhalo"
    with h5py.File(
        ROOT.parent / f"MergerTreeInfoLimit/data/raw/snap99/{field}.hdf5"
    ) as f:
        ds = f[group][field]
        return ds[:, 4] if field == "SubhaloMassType" else ds[:]


def sample():
    mass = read("SubhaloMassType").astype(float) * 1e10 / 0.6774
    group = read("SubhaloGrNr")
    central = read("GroupFirstSub")
    flag = read("SubhaloFlag")
    ids = np.flatnonzero((mass >= 10**10.5) & (mass <= 10**11.5))
    status = {
        int(i): "flag"
        if not flag[i]
        else "satellite"
        if central[group[i]] != i
        else "candidate"
        for i in ids
    }
    rng = np.random.default_rng(46)
    edges = np.linspace(10.5, 11.5, 5)
    dev = []
    for j in range(4):
        pool = [
            i
            for i in ids
            if status[i] == "candidate"
            and min(3, int((np.log10(mass[i]) - 10.5) * 4)) == j
        ]
        order = rng.permutation(pool)
        print(j, len(order))
        dev.extend(order[:5].tolist())
        a, b = np.rint([0.70 * (len(order) - 5), 0.85 * (len(order) - 5)]).astype(int)
        for tag, sub in zip(
            ["dev", "train", "validation", "test"],
            [order[:5], order[5 : 5 + a], order[5 + a : 5 + b], order[5 + b :]],
        ):
            for i in sub:
                status[int(i)] = tag
    assert len(dev) == 20
    active = [i for i in ids if status[i] in ["dev", "train", "validation", "test"]]
    assert len(set(group[active])) == len(active)
    with (ROOT / "splits/galaxies.csv").open("w") as out:
        w = csv.writer(out)
        w.writerow(["sid", "fof", "stellar_mass_msun", "split_or_exclusion"])
        for i in ids:
            w.writerow([i, group[i], mass[i], status[i]])
    config = {
        "seed": 46,
        "edges": edges.tolist(),
        "development": dev,
        "below_or_above_mass_range": len(mass) - len(ids),
        "counts": {x: list(status.values()).count(x) for x in set(status.values())},
    }
    print(config)
    (ROOT / "splits/config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    sample()
