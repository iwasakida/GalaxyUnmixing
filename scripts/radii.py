"""Mass fractions in physical shells and projected annuli, using particle coordinates."""

import csv
import sys

import h5py
import numpy as np
from dev import DEV, IDS, OUT


def rows_for(sid):
    folder = DEV / "derived"
    with (
        h5py.File(folder / f"maps_{sid}.h5") as maps,
        h5py.File(folder / f"stars_{sid}.h5") as stars,
        h5py.File(folder / f"origins_{sid}.h5") as labels,
    ):
        take = stars["inside_3rhalf"][:]
        pos = stars["xyz_kpc"][:][take]
        half = stars.attrs["rhalf_kpc"]
        mass = stars["mass_msun"][:][take]
        donor = labels["donor_id"][:][take]
        host = labels["host_node"][:][take]
        rank = maps["donor_id"][:2]
    for plane, axes in [
        ("xyz", [0, 1, 2]),
        ("xy", [0, 1]),
        ("yz", [1, 2]),
        ("zx", [2, 0]),
    ]:
        r = np.linalg.norm(pos[:, axes], axis=1)
        for lo, hi in [(0, 1), (1, 2), (2, 3), (0, 3)]:
            inside = (
                ((r >= lo * half) & (r < hi * half)) if hi < 3 else (r >= lo * half)
            )
            total = mass[inside].sum()
            if not total:
                continue
            row = {
                "sid": sid,
                "projection": plane,
                "lo_rhalf": lo,
                "hi_rhalf": hi,
                "lo_kpc": lo * half,
                "hi_kpc": hi * half,
                "mass_msun": total,
                "main": mass[inside & (host != -1) & (donor == -1)].sum() / total,
                "unknown": mass[inside & (host == -1)].sum() / total,
                "completed": mass[inside & (donor != -1)].sum() / total,
            }
            for i in range(2):
                row[f"donor{i + 1}"] = (
                    mass[inside & (donor == rank[i])].sum() / total
                    if i < len(rank)
                    else 0
                )
            assert abs(row["main"] + row["unknown"] + row["completed"] - 1) < 1e-10
            yield row


if __name__ == "__main__":
    if sys.argv[1:]:
        for sid in map(int, sys.argv[1:]):
            for row in rows_for(sid):
                if row["projection"] == "xyz":
                    print(
                        sid,
                        row["lo_rhalf"],
                        row["hi_rhalf"],
                        *(
                            round(row[k] * 100, 2)
                            for k in [
                                "main",
                                "completed",
                                "donor1",
                                "donor2",
                                "unknown",
                            ]
                        ),
                    )
    else:
        rows = [r for sid in IDS for r in rows_for(sid)]
        with (OUT / "radii.csv").open("w") as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
