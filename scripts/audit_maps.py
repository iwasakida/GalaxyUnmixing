"""Read back all on-disk maps and compare masses to particle sums, not projection code."""

import csv
import json
from itertools import combinations

import h5py
import numpy as np
from dev import DEV, IDS, OUT, ROOT
from PIL import Image


def audit(sid):
    data = DEV / "derived"
    ref = json.loads((DEV / "raw/assembly.json").read_text())[str(sid)]
    with (
        h5py.File(data / f"stars_{sid}.h5") as stars,
        h5py.File(data / f"origins_{sid}.h5") as labels,
        h5py.File(data / f"maps_{sid}.h5") as maps,
    ):
        keep = stars["inside_3rhalf"][:]
        mass = stars["mass_msun"][:][keep]
        assert (
            abs(
                stars["mass_msun"][:].sum()
                * stars.attrs["h"]
                / 1e10
                / ref["StellarMassTotal"]
                - 1
            )
            < 1e-4
        )
        host = labels["host_node"][:][keep]
        donor = labels["donor_id"][:][keep]
        codes = maps["donor_id"][:]
        expected = [mass[(host != -1) & (donor == -1)].sum(), mass[host == -1].sum()]
        expected.extend(mass[donor == k].sum() for k in codes)
        assert np.isclose(sum(expected), mass.sum(), rtol=1e-11)
        error = 0.0
        for plane in ("xy", "yz", "zx"):
            with Image.open(ROOT / f"figures/{sid}_{plane}.png") as img:
                assert img.size == (1800, 1080)
                img.verify()
            view = maps[plane]
            x = view["input"][:]
            assert x.shape == (5, 64, 64) and np.isfinite(x).all()
            m = x[0] * (maps.attrs["radius_kpc"] / 32) ** 2
            valid = view["valid"][:]
            assert np.array_equal(valid, m > 0)
            assert not x[:, ~valid].any()
            components = view["components"][:]
            assert np.allclose(expected, components.sum((1, 2)), rtol=1e-10)
            assert np.allclose(view["teacher"][:].sum(0), m, rtol=1e-10)
            error = max(error, abs(m.sum() / mass.sum() - 1))
        return [sid, len(mass), len(codes), len(labels["checked_nodes"]), error]


if __name__ == "__main__":
    rows = list(csv.DictReader((ROOT / "splits/galaxies.csv").open()))
    sets = {
        tag: {r["fof"] for r in rows if r["split_or_exclusion"] == tag}
        for tag in ("train", "validation", "test", "dev")
    }
    assert all(a.isdisjoint(b) for a, b in combinations(sets.values(), 2))
    assert set(IDS) == {int(r["sid"]) for r in rows if r["split_or_exclusion"] == "dev"}
    results = [audit(sid) for sid in IDS]
    with (OUT / "map_checks.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "sid",
                "stars_in_sphere",
                "donors",
                "nodes_including_root",
                "max_mass_relative_error",
            ]
        )
        w.writerows(results)
    print(
        "verified",
        len(results) * 3,
        "views",
        sum(r[1] for r in results),
        "stars; worst mass error",
        max(r[-1] for r in results),
    )
