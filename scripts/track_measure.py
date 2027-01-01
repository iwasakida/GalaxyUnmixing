"""Measure the same surviving stars on the evolving progenitor's images."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import h5py
import numpy as np
from memory_bits import FIELDS, VIEWS, measure
from memory_split import project
from track_fetch import DATA, OUT, ROOT, TIME, path, read, save

inventory = import_module("01_inventory")
SCALE = inventory.TIMES["scale_factor"]


def snapshot(r, tree):
    j = int(r["row"])
    snap = int(r["snap"])
    with h5py.File(path(r)) as f:
        hdr = f["Header"].attrs
        a, h, box = [float(hdr[k]) for k in ["Time", "HubbleParam", "BoxSize"]]
        assert hdr["SimulationName"] == "L75n1820TNG" and np.isclose(
            a, SCALE[snap], atol=1e-6
        )
        assert tree["SubfindID"][j] == hdr["CutoutID"] == int(r["sub"])
        assert tree["SnapNum"][j] == hdr["SnapshotNumber"] == snap
        g = f["PartType4"]
        formed = g["GFM_StellarFormationTime"][:].astype(float)
        mass = g["Masses"][:].astype(float) * 1e10 / h
        assert (
            abs(
                mass[formed > 0].sum()
                / (float(tree["SubhaloMassType"][j, 4]) * 1e10 / h)
                - 1
            )
            < 1e-4
        )
        r3 = 3 * float(tree["SubhaloHalfmassRadType"][j, 4]) * a / h
        pos = g["Coordinates"][:].astype(float) - tree["SubhaloPos"][j].astype(float)
        pos = ((pos + box / 2) % box - box / 2) * a / h
        use = (formed > 0) & (np.linalg.norm(pos, axis=1) <= r3)
        assert r3 > 0 and np.max(formed[use]) <= a + 1e-6
        age = inventory.age_at(
            a, hdr["Omega0"], hdr["OmegaLambda"], h
        ) - inventory.age_at(
            np.minimum(formed[use], a), hdr["Omega0"], hdr["OmegaLambda"], h
        )
        ids = g["ParticleIDs"][:][use]
        data = {
            "xyz_kpc": pos[use],
            "velocity_kms": g["Velocities"][:][use].astype(float) * np.sqrt(a)
            - tree["SubhaloVel"][j],
            "age_gyr": age,
            "mass_msun": mass[use],
            "metallicity": g["GFM_Metallicity"][:][use],
        }
        assert len(np.unique(ids)) == len(ids) and ids.dtype == np.uint64
        assert all(np.isfinite(x).all() for x in data.values())
        return ids, data, r3


def tags(r):
    prefix = ROOT / f"data/{r['source']}/derived"
    with (
        h5py.File(prefix / f"stars_{r['sid']}.h5") as s,
        h5py.File(prefix / f"origins_{r['sid']}.h5") as o,
    ):
        assert np.array_equal(s["particle_id"][:], o["particle_id"][:])
        ids = s["particle_id"][:]
        donor = o["donor_id"][:]
        before = s["a_form"][:] <= SCALE[np.argmin(abs(TIME - float(r["hi"])))]
        return ids[before & (donor == -1) & (o["host_node"][:] != -1)], ids[
            before & (donor == int(r["donor"]))
        ]


def scores(r, frame, cohort, split_ids, initial):
    ids, data, radius = frame
    first = np.isin(ids, split_ids)
    tag = [np.isin(ids, c) for c in cohort]
    start = [np.isin(ids, c) for c in initial]
    assert all(x.sum() == len(c) for x, c in zip(tag, cohort))
    pix = np.floor((data["xyz_kpc"] / radius + 1) * 32).astype(int).clip(0, 63)
    out = {
        k: r[k]
        for k in ["sid", "donor", "mu", "rank", "target", "elapsed", "snap", "sub"]
    }
    out.update(
        radius=radius / 3,
        n_all=len(ids),
        n_main=int(tag[0].sum()),
        n_side=int(tag[1].sum()),
        retained_main=int(start[0].sum()),
        retained_side=int(start[1].sum()),
    )
    variants = {"split": [], "same": [], "open": []}
    cover = []
    for b, build in enumerate([first, ~first, np.ones(len(first), bool)]):
        source = {k: v[build] for k, v in data.items()}
        for v, plane in enumerate(VIEWS):
            image, mask, _ = project(source, np.zeros(build.sum(), int), radius, plane)
            ix = pix[:, v] + 64 * pix[:, (v + 1) % 3]
            visible = (~build & mask.ravel()[ix]) if b < 2 else build
            for name, group in (
                [("same", tag)] if b == 2 else [("split", tag), ("open", start)]
            ):
                used = visible & (group[0] | group[1])
                if name == "split":
                    cover.append(
                        [
                            float((visible & g).sum() / max(1, (~build & g).sum()))
                            for g in group
                        ]
                    )
                if any((g & visible).sum() < 10 for g in group):
                    return None
                rng = np.random.default_rng(
                    [46, int(r["sid"]), int(r["rank"]), int(r["snap"]), b, v]
                )
                z, _, _ = measure(
                    image, ix[used], data["mass_msun"][used], group[1][used], rng
                )
                variants[name].append(z[:, 0] - z[:, 1:].mean(1))
    out["cover_main"], out["cover_side"] = np.mean(cover, axis=0)
    for name, vals in variants.items():
        for k, x in zip(FIELDS, np.mean(vals, axis=0)):
            out[name + "_" + k] = x
    return out


def event(rows):
    rows = sorted(rows, key=lambda r: float(r["target"]))
    r = rows[0]
    out = DATA / "events" / f"{r['donor']}.h5"
    if out.exists():
        return
    with h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as tree:
        frames = [snapshot(s, tree) for s in rows]
    initial = [np.intersect1d(ids, frames[0][0], assume_unique=True) for ids in tags(r)]
    cohort = initial.copy()
    for ids, _, _ in frames[1:]:
        cohort = [np.intersect1d(g, ids, assume_unique=True) for g in cohort]
    all_ids = np.unique(np.concatenate([x[0] for x in frames]))
    split = all_ids[
        np.random.default_rng([46, int(r["sid"])]).random(len(all_ids)) < 0.5
    ]
    results = []
    status = "too_few"
    if min(map(len, cohort)) >= 100:
        status = "ok"
        for s, frame in zip(rows, frames):
            record = scores(s, frame, cohort, split, initial)
            if record is None:
                status = "sparse"
                break
            results.append(record)
    with h5py.File(out.with_suffix(".tmp"), "w") as f:
        f.attrs.update(
            status=status,
            main0=len(initial[0]),
            side0=len(initial[1]),
            main=len(cohort[0]),
            side=len(cohort[1]),
        )
        for key, ids in zip(["main", "side"], cohort):
            f.create_dataset(key, data=ids, compression="gzip", shuffle=True)
        if status == "ok":
            for key in results[0]:
                if key not in ("donor", "sid"):
                    f[key] = [float(row[key]) for row in results]
    out.with_suffix(".tmp").replace(out)


def combine(groups):
    selection = []
    series = []
    for key, rows in groups.items():
        with h5py.File(DATA / "events" / f"{key}.h5") as f:
            info = {k: rows[0][k] for k in ["sid", "donor", "mu", "rank", "lo"]}
            selection.append({**info, **dict(f.attrs)})
            if f.attrs["status"] == "ok":
                cols = {k: f[k][:] for k in f if k not in ("main", "side")}
                for j in range(len(rows)):
                    series.append({**info, **{k: v[j] for k, v in cols.items()}})
    save(OUT / "selection.csv", selection)
    save(OUT / "series.csv", series)


if __name__ == "__main__":
    (DATA / "events").mkdir(exist_ok=True)
    groups = {}
    for r in read(OUT / "epochs.csv"):
        groups.setdefault(r["donor"], []).append(r)
    pending = groups.copy()
    with ProcessPoolExecutor(3) as pool:
        while pending:
            ready = [k for k, v in pending.items() if all(path(r).exists() for r in v)]
            if not ready:
                if "--watch" not in sys.argv:
                    raise RuntimeError(f"{len(pending)} incomplete")
                time.sleep(15)
                continue
            for key, _ in zip(ready, pool.map(event, [pending[k] for k in ready])):
                del pending[key]
                print(key, len(pending), flush=True)
    combine(groups)
