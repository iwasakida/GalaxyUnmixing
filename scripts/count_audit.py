"""Check sample membership and raw-map conservation independently of model fitting."""

import csv
import json

import h5py
import numpy as np
from count_data import CANDIDATES, OUT, derived, raw, save, split


def audit():
    rows = []
    for path in sorted(OUT.glob("label_*.json")):
        r = json.loads(path.read_text())
        sid = r["sid"]
        assert r["split"] == split[sid]
        with (
            h5py.File(derived / f"stars_{sid}.h5") as s,
            h5py.File(derived / f"origins_{sid}.h5") as o,
            h5py.File(derived / f"maps_{sid}.h5") as f,
        ):
            assert np.array_equal(s["particle_id"][:], o["particle_id"][:])
            keep = s["inside_3rhalf"][:]
            m = s["mass_msun"][:][keep]
            host = o["host_node"][:][keep]
            donor = o["donor_id"][:][keep]
            assert np.isclose(m[donor != -1].sum(), r["D"], rtol=1e-11)
            assert np.isclose(m.sum(), r["M"], rtol=1e-11)
            assert np.isclose(m[host == -1].sum() / m.sum(), r["unknown"], rtol=1e-11)
            ids = f["donor_id"][:]
            for snap, subid, _, _, size in o["checked_nodes"][:]:
                p = (
                    raw / "ids" / f"{snap}_{subid}.h5"
                    if snap != 99
                    else raw / f"{sid}_stars.h5"
                )
                assert p.stat().st_size == size
            errors = []
            for view in ["xy", "yz", "zx"]:
                x = f[view + "/input"][:]
                assert x.shape == (5, 64, 64) and np.isfinite(x).all()
                area = (f.attrs["radius_kpc"] / 32) ** 2
                pixels = x[0] * area
                assert np.allclose(
                    pixels, f[view + "/teacher"][:].sum(axis=0), rtol=1e-10
                )
                masses = f[view + "/components"][2:].sum((1, 2))
                assert np.allclose(
                    masses, [m[donor == key].sum() for key in ids], rtol=1e-10
                )
                errors.append(abs(pixels.sum() / m.sum() - 1))
        assert max(errors) < 1e-10
        rows.append(
            {
                "sid": sid,
                "split": split[sid],
                "n": len(m),
                "error": max(errors),
                "decision": r["decision"],
            }
        )
    save("map_checks.csv", rows)
    fof = {int(r["sid"]): r["fof"] for r in CANDIDATES}
    seen = set()
    for part in ["train", "validation", "test"]:
        with (OUT / f"{part}_pairs.csv").open() as f:
            for row in csv.DictReader(f):
                logmass = []
                for k in ["one", "two"]:
                    i = int(row[k])
                    record = json.loads((OUT / f"label_{i}.json").read_text())
                    assert (
                        record["decision"] == k
                        and record["split"] == part
                        and fof[i] not in seen
                    )
                    seen.add(fof[i])
                    logmass.append(np.log10([record["M"], record["D"]]))
                assert np.all(abs(logmass[0] - logmass[1]) <= 0.1)
    print(
        len(rows), sum(r["n"] for r in rows), max(r["error"] for r in rows), len(seen)
    )


if __name__ == "__main__":
    audit()
