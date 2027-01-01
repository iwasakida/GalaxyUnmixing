"""Audit stellar birth-snapshot hosts for two TNG100-1 galaxies."""

import csv
import json
import time

import h5py
import numpy as np
from lineage import load_tree, match, partition, trace
from source import RAW, ROOT

DERIVED = ROOT / "data/derived"
RESULTS = ROOT / "results"
TIMES = np.genfromtxt(RAW / "snapshots.csv", names=True, delimiter=",")
LOOKBACK = TIMES["lookback_from_z0_gyr"]


def save_csv(name, rows):
    path = RESULTS / name
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def read_members(path, node):
    with h5py.File(path) as cutout:
        header = cutout["Header"].attrs
        assert header["SimulationName"] == "L75n1820TNG"
        assert header["CutoutType"] == "subhalo" and header["CutoutID"] == node.sid
        assert header["SnapshotNumber"] == node.snap
        ids = cutout["PartType4/ParticleIDs"][:]
        assert len(ids) == node.count
        return ids


def analyze(sid):
    start = time.monotonic()
    with h5py.File(RAW / f"{sid}_tree.h5") as tree:
        nodes = load_tree(tree)
        root = int(tree["SubhaloID"][0])
    assert nodes[root].sid == sid and nodes[root].snap == 99
    owners = partition(nodes, root)
    for k in nodes:
        trace(nodes, owners, k)
    with h5py.File(DERIVED / f"stars_{sid}.h5") as stars:
        data = {
            name: stars[name][:]
            for name in (
                "particle_id",
                "a_form",
                "age_gyr",
                "mass_msun",
                "first_snap",
                "delay_gyr",
                "inside_3rhalf",
            )
        }
        h = stars.attrs["h"]
    ids = data["particle_id"]
    mass = data["mass_msun"]
    first = data["first_snap"]
    assigned = np.full(len(ids), -1, dtype=np.int64)
    history = []
    host_sid = np.full(len(ids), -1, dtype=np.int64)
    donor = np.full(len(ids), -1, dtype=np.int64)
    youngest = np.full(len(ids), np.nan)
    oldest = youngest.copy()
    merge_snaps = set()
    by_snap = {}
    for key, n in nodes.items():
        by_snap.setdefault(n.snap, []).append((key, n))
        if owners[key] == key:
            merge_snaps.add(nodes[n.descendant].snap)
    for snap in np.unique(first):
        mask = first == snap
        lists = []
        for key, node in by_snap.get(snap, []):
            if node.count == 0:
                continue
            path = (
                RAW / f"{sid}_stars.h5"
                if snap == 99
                else RAW / "ids" / f"{snap}_{node.sid}.h5"
            )
            lists.append((key, read_members(path, node)))
        assigned[mask] = match(ids[mask], lists)
    for key, n in nodes.items():
        mask = assigned == key
        host_sid[mask] = n.sid
        donor[mask] = owners[key]
        if owners[key] != -1:
            direct = nodes[owners[key]]
            youngest[mask] = LOOKBACK[nodes[direct.descendant].snap]
            oldest[mask] = LOOKBACK[direct.snap]
        history.append(
            {
                "sid": sid,
                "snap": n.snap,
                "subfind": n.sid,
                "node": key,
                "descendant": n.descendant,
                "direct_donor": owners[key],
                "matched": int(mask.sum()),
                "mass_msun": mass[mask].sum(),
            }
        )
    category = np.where(
        assigned == -1, "unknown", np.where(donor == -1, "main", "donor")
    )
    # A merger ending at the first saved epoch may hide a star's original host.
    sensitive = np.isin(first, list(merge_snaps))
    data.update(
        host_node=assigned,
        host_subfind=host_sid,
        donor_id=donor,
        origin=category.astype("S7"),
        merger_recent_gyr=youngest,
        merger_old_gyr=oldest,
        merger_at_first=sensitive,
    )
    samples = []
    for key in np.unique(donor[donor != -1]):
        rows = np.flatnonzero(donor == key)
        for i in rows[np.argsort(first[rows])[[0, len(rows) // 2, -1]]]:
            route = trace(nodes, owners, assigned[i])
            samples.append(
                {
                    "sid": sid,
                    "donor": key,
                    "particle_id": ids[i],
                    "first_snap": first[i],
                    "birth_proxy_sid": host_sid[i],
                    "route": " > ".join(
                        f"{nodes[n].snap}/{nodes[n].sid}" for n in route
                    ),
                }
            )
    save_csv(f"branches_{sid}.csv", history)
    save_csv(
        f"traces_{sid}.csv", list({row["particle_id"]: row for row in samples}.values())
    )
    target = DERIVED / f"origins_{sid}.h5"
    with h5py.File(target.with_suffix(".tmp"), "w") as f:
        f.attrs.update(
            run="TNG100-1",
            snap=99,
            subfind_id=sid,
            origin_definition="First stored epoch at or after formation; unmatched=unknown",
            donor_definition="Last secondary node before joining main; -1 if main or unknown",
            times="Lookback Gyr at z=0; merger bounds only for donors",
        )
        for name, array in data.items():
            f.create_dataset(name, data=array, compression="gzip", shuffle=True)
    target.with_suffix(".tmp").replace(target)
    official = json.loads((RAW / "assembly.json").read_text())[str(sid)]
    assert abs(official["StellarMassTotal"] * 1e10 / h / mass.sum() - 1) < 1e-4
    reference = (
        official["StellarMassFromCompletedMergers"] / official["StellarMassTotal"]
    )
    rows = []
    for scope, mask in [
        ("all", np.ones(len(ids), bool)),
        ("3rhalf", data["inside_3rhalf"]),
        ("exclude_merger_epoch", ~sensitive),
    ]:
        total = mass[mask].sum()
        groups = {
            k: mask & (category == k) for k in ["main", "donor", "other", "unknown"]
        }
        amounts = {k: mass[v].sum() for k, v in groups.items()}
        error = abs(sum(amounts.values()) / total - 1)
        assert error < 1e-6
        budget = {
            "sid": sid,
            "scope": scope,
            "stars": int(mask.sum()),
            "total_msun": total,
            "closure_error": error,
            "sensitive_fraction": mass[mask & sensitive].sum() / total,
        }
        for k, v in groups.items():
            budget.update(
                {
                    k + "_n": int(v.sum()),
                    k + "_msun": amounts[k],
                    k + "_fraction": amounts[k] / total,
                }
            )
        budget["direct_donors"] = len(np.unique(donor[groups["donor"]]))
        budget["official_donor_fraction"] = reference if scope == "all" else ""
        budget["delta_pp"] = (
            100 * (amounts["donor"] / total - reference) if scope == "all" else ""
        )
        budget["audit_seconds"] = round(time.monotonic() - start, 3)
        budget["input_bytes"] = sum(
            path.stat().st_size for path in RAW.glob(f"{sid}_*")
        ) + sum(
            (RAW / "ids" / f"{n.snap}_{n.sid}.h5").stat().st_size
            for n in nodes.values()
            if n.snap in first and n.snap != 99 and n.count
        )
        rows.append(budget)
    donors = []
    for key in np.unique(donor[donor != -1]):
        mask = donor == key
        i = np.flatnonzero(mask)[0]
        donors.append(
            {
                "sid": sid,
                "donor": key,
                "last_subfind": nodes[key].sid,
                "last_snap": nodes[key].snap,
                "first_join_snap": nodes[nodes[key].descendant].snap,
                "n": int(mask.sum()),
                "mass_msun": mass[mask].sum(),
                "fraction_of_donors": mass[mask].sum() / mass[donor != -1].sum(),
                "recent_gyr": youngest[i],
                "old_gyr": oldest[i],
            }
        )
    return rows, sorted(donors, key=lambda r: -r["mass_msun"])


if __name__ == "__main__":
    audits = []
    contributions = []
    for sid in (542816, 214458):
        rows, donors = analyze(sid)
        audits.extend(rows)
        contributions.extend(donors)
        print(rows[0])
    save_csv("origin_audit.csv", audits)
    save_csv("donors.csv", contributions)
