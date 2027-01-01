"""Validate and convert TNG100-1 pilot inputs, keeping IDs as uint64."""

import csv
import json
import sys

import h5py
import numpy as np
import requests
from source import BASE, RAW, ROOT

RESULTS = ROOT / "results"
DERIVED = ROOT / "data/derived"
TIMES = np.genfromtxt(RAW / "snapshots.csv", delimiter=",", names=True)
assert np.array_equal(TIMES["snap"], np.arange(100))
assert np.all(np.diff(TIMES["scale_factor"]) > 0)


def age_at(a, omega_m, omega_l, h):
    hubble_time = 3.085677581491367e19 / (100 * h) / (365.25 * 86400 * 1e9)
    return (
        2
        * hubble_time
        / (3 * np.sqrt(omega_l))
        * np.arcsinh(np.sqrt(omega_l / omega_m) * a**1.5)
    )


def validate(sid, raw=RAW, derived=DERIVED, results=RESULTS):
    info = json.loads((raw / f"{sid}_info.json").read_text())
    with (
        h5py.File(raw / f"{sid}_stars.h5") as stars,
        h5py.File(raw / f"{sid}_tree.h5") as tree,
    ):
        hdr = stars["Header"].attrs
        assert hdr["SimulationName"] == "L75n1820TNG" and hdr["CutoutType"] == "subhalo"
        assert hdr["CutoutID"] == info["id"] == tree["SubfindID"][0] == sid
        assert hdr["SnapshotNumber"] == tree["SnapNum"][0] == 99
        a, h, box = (float(hdr[k]) for k in ("Time", "HubbleParam", "BoxSize"))
        particle = {key: ds[:] for key, ds in stars["PartType4"].items()}
        ids = particle["ParticleIDs"]
        assert len(ids) == len(np.unique(ids)) == hdr["NumPart_ThisFile"][4]
        assert ids.dtype == np.uint64
        assert all(
            len(x) == len(ids) and np.isfinite(x).all() for x in particle.values()
        )
        keep = particle["GFM_StellarFormationTime"] > 0
        formed = particle["GFM_StellarFormationTime"][keep].astype(float)
        mass = particle["Masses"][keep].astype(float) * 1e10 / h
        assert np.all(mass > 0) and np.all(formed <= a + 1e-12)
        formed = np.minimum(formed, a)  # z=0 float32 formation epochs may round to 1.
        catalog_mass = float(tree["SubhaloMassType"][0, 4]) * 1e10 / h
        error = abs(mass.sum() / catalog_mass - 1)
        assert (
            error < 1e-4
            and abs(mass.sum() / (info["mass_stars"] * 1e10 / h) - 1) < 1e-4
        )
        center = tree["SubhaloPos"][0].astype(float)
        offset = particle["Coordinates"][keep].astype(float) - center
        pos = ((offset + box / 2) % box - box / 2) * a / h
        vel = (
            particle["Velocities"][keep].astype(float) * np.sqrt(a)
            - tree["SubhaloVel"][0]
        )
        cosmology = (hdr["Omega0"], hdr["OmegaLambda"], h)
        assert (
            np.max(abs(age_at(TIMES["scale_factor"], *cosmology) - TIMES["age_gyr"]))
            < 1e-4
        )
        age = age_at(a, *cosmology) - age_at(formed, *cosmology)
        first = np.searchsorted(TIMES["scale_factor"], formed)
        delay = TIMES["age_gyr"][first] - age_at(formed, *cosmology)
        assert np.all(delay >= -1e-5)
        rhalf = float(tree["SubhaloHalfmassRadType"][0, 4]) * a / h
        data = {
            "particle_id": ids[keep],
            "mass_msun": mass,
            "xyz_kpc": pos,
            "velocity_kms": vel,
            "metallicity": particle["GFM_Metallicity"][keep],
            "a_form": formed,
            "age_gyr": age,
            "first_snap": first,
            "delay_gyr": delay,
            "inside_3rhalf": np.linalg.norm(pos, axis=1) <= 3 * rhalf,
        }
        target = derived / f"stars_{sid}.h5"
        with h5py.File(target.with_suffix(".tmp"), "w") as output:
            for name, values in data.items():
                output.create_dataset(name, data=values, compression="gzip")
            output.attrs.update(sid=sid, h=h, rhalf_kpc=rhalf)
        target.with_suffix(".tmp").replace(target)
        check = {
            "subfind_id": sid,
            "snap": 99,
            "particles": len(ids),
            "stars": len(mass),
            "unique_ids": True,
            "mass_msun": mass.sum(),
            "catalog_msun": catalog_mass,
            "relative_error": error,
            "rhalf_kpc": rhalf,
            "first_snap_min": int(first.min()),
            "median_delay_myr": 1000 * np.median(delay),
            "max_delay_myr": 1000 * delay.max(),
        }
        print(check)
        (results / f"check_{sid}.json").write_text(json.dumps(check, indent=2))


def inventory():
    with (RESULTS / "inventory.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "role",
                "path",
                "source",
                "run",
                "snap",
                "subfind",
                "array",
                "shape",
                "dtype",
                "file_bytes",
                "status",
            ]
        )
        for path in sorted(RAW.rglob("*")):
            if not path.is_file() or path.suffix == ".part":
                continue
            if path.parent.name == "ids":
                snap, sid = path.stem.split("_")
                role = "membership"
                source = BASE + f"{snap}/subhalos/{sid}/cutout.hdf5?stars=ParticleIDs"
            elif path.name == "snapshots.csv":
                snap, sid, role, source = (
                    "0-99",
                    "",
                    "time",
                    "MergerTreeInfoLimit/data/derived/snapshots.csv",
                )
            elif path.name == "assembly.json":
                snap, sid, role, source = (
                    99,
                    "542816|214458",
                    "reference",
                    json.loads(path.read_text())["source"],
                )
            else:
                sid, role = path.stem.split("_")
                snap = 99
                source = (
                    BASE
                    + f"99/subhalos/{sid}/"
                    + {
                        "tree": "sublink_gal/full.hdf5",
                        "stars": "cutout.hdf5",
                        "info": "",
                    }[role]
                )
            row = [role, path.relative_to(ROOT), source, "TNG100-1", snap, sid]
            if path.suffix == ".h5":
                with h5py.File(path) as f:

                    def record(name, obj, row=row, path=path):
                        if isinstance(obj, h5py.Dataset):
                            writer.writerow(
                                row
                                + [
                                    name,
                                    obj.shape,
                                    obj.dtype,
                                    path.stat().st_size,
                                    "present",
                                ]
                            )

                    f.visititems(record)
            else:
                writer.writerow(row + ["", "", "", path.stat().st_size, "present"])
    (RESULTS / "environment.txt").write_text(
        f"Python {sys.version}\nnumpy {np.__version__}\nh5py {h5py.__version__}\nrequests {requests.__version__}\n"
    )


if __name__ == "__main__":
    for sid in [542816, 214458]:
        validate(sid)
    inventory()
