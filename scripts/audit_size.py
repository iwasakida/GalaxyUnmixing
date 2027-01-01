"""Check splits, particle manifests and projected mass without retraining."""

import csv
import hashlib
import json
from collections import Counter

import h5py
import numpy as np
from size_sample import DERIVED, OUT, RAW, ROOT


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def audit():
    with (ROOT / "splits/galaxies.csv").open() as f:
        fof = {int(r["sid"]): int(r["fof"]) for r in csv.DictReader(f)}
    for key in ["count", "peak"]:
        meta = json.loads((OUT / f"{key}_frozen.json").read_text())
        assert len({fof[i] for i in meta["train"] + meta["test"]}) == len(
            meta["train"]
        ) + len(meta["test"])
        for file, digest in meta["sha256"].items():
            path = next(
                p / file for p in [ROOT, OUT, ROOT / "scripts"] if (p / file).exists()
            )
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        rows = read(key + "_predictions.csv")
        assert [int(r["sid"]) for r in rows] == meta["test"]
        print(key, len(meta["train"]), Counter(r["split"] for r in rows))
        if key == "peak":
            print(
                "out of range",
                [
                    sum(not 0 <= float(r[m]) <= 0.5 for r in rows)
                    for m in ["control", "radial", "spatial"]
                ],
            )
    pairs = read("pairs.csv")
    assert len({r[k] for k in ["one", "two"] for r in pairs}) == len(pairs) * 2
    for x, limit in zip("MDR", [0.1, 0.1, 0.06]):
        delta = np.array([float(r["delta_" + x]) for r in pairs])
        assert np.max(abs(delta)) <= limit
        print(x, delta.mean(), np.mean(abs(delta)), np.max(abs(delta)))
    ids = set()
    stars = 0
    errors = []
    for r in read("selection.csv"):
        i = int(r["sid"])
        stars += int(r["scope_stars"])
        with h5py.File(DERIVED / f"origins_{i}.h5") as f:
            for snap, sid, _, _, size in f["checked_nodes"][:]:
                if snap == 99:
                    continue
                p = RAW / "ids" / f"{snap}_{sid}.h5"
                assert p.stat().st_size == size
                ids.add(p)
        with h5py.File(DERIVED / f"maps_{i}.h5") as f:
            for plane in ["xy", "yz", "zx"]:
                g = f[plane]
                mass = g["input"][0].sum() * (f.attrs["radius_kpc"] / 32) ** 2
                errors.append(abs(mass / float(r["M"]) - 1))
    assert ids == set((RAW / "ids").glob("*.h5"))
    assert max(errors) < 1e-9
    print("ids, stars, maps, max mass error", len(ids), stars, len(errors), max(errors))


if __name__ == "__main__":
    audit()
