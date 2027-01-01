"""Post-hoc stress test: separate particles for the observable and the origin."""

from importlib import import_module

import h5py
import numpy as np
from memory_bits import FIELDS, VIEWS, measure
from memory_events import OUT, ROOT, read, save
from memory_stats import bins, slopes

project = import_module("04_maps").project


def split(i, events):
    folder = ROOT / f"data/{events[0]['source']}/derived"
    with (
        h5py.File(folder / f"stars_{i}.h5") as s,
        h5py.File(folder / f"origins_{i}.h5") as o,
    ):
        use = s["inside_3rhalf"][:]
        d = {
            k: s[k][:][use]
            for k in ["xyz_kpc", "mass_msun", "velocity_kms", "age_gyr", "metallicity"]
        }
        radius = 3 * s.attrs["rhalf_kpc"]
        donors = o["donor_id"][:][use]
        main = (donors == -1) & (o["host_node"][:][use] != -1)
    pix = np.floor((d["xyz_kpc"] / radius + 1) * 32).astype(int).clip(0, 63)
    first = np.random.default_rng([46, i]).random(len(main)) < 0.5
    results = [[] for e in events]
    for swap, build in enumerate((first, ~first)):
        data = {k: v[build] for k, v in d.items()}
        for v, plane in enumerate(VIEWS):
            image, mask, _ = project(data, np.zeros(build.sum(), int), radius, plane)
            ix = pix[:, v] + 64 * pix[:, (v + 1) % 3]
            for j, e in enumerate(events):
                source = donors == int(e["donor"])
                use = (source | main) & ~build & mask.ravel()[ix]
                rng = np.random.default_rng([46, i, j, swap, v])
                info, _, _ = measure(
                    image, ix[use], d["mass_msun"][use], source[use], rng
                )
                results[j].append(info[:, 0] - info[:, 1:].mean(1))
    for e, vals in zip(events, results):
        yield {**e, **dict(zip(FIELDS, np.mean(vals, axis=0)))}


if __name__ == "__main__":
    events = read(OUT / "events.csv")
    rows = [
        r
        for i in dict.fromkeys(e["sid"] for e in events)
        for r in split(int(i), [e for e in events if e["sid"] == i])
    ]
    save(OUT / "split_bits.csv", rows)
    save(OUT / "split_bins.csv", bins(rows, FIELDS))
    save(
        OUT / "split_slopes.csv",
        slopes([r for r in rows if np.isfinite(float(r["mu"]))], FIELDS),
    )
