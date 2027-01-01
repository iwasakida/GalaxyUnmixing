"""Extract only positive membership matches. Keep a manifest of every searched host."""

import json
import sys
from importlib import import_module

import h5py
import numpy as np
from dev import DEV, IDS, OUT
from lineage import load_tree, match, partition, trace

inventory = import_module("01_inventory")
origins = import_module("02_origins")
raw = DEV / "raw"
derived = DEV / "derived"


def validate_star_file(sid, raw=raw, derived=derived, out=OUT):
    if not (derived / f"stars_{sid}.h5").exists():
        inventory.validate(sid, raw, derived, out)


def assign(sid, raw=raw, derived=derived, out=OUT):
    validate_star_file(sid, raw, derived, out)
    with h5py.File(derived / f"stars_{sid}.h5") as stars:
        ids = stars["particle_id"][:]
        first = stars["first_snap"][:]
        mass = stars["mass_msun"][:]
    with h5py.File(raw / f"{sid}_tree.h5") as tree:
        nodes = load_tree(tree)
        owners = partition(nodes, int(tree["SubhaloID"][0]))
    by_snap = {}
    for key, n in nodes.items():
        if n.count:
            by_snap.setdefault(n.snap, []).append((key, n))
    host = np.full(len(ids), -1, dtype=np.int64)
    donor = np.full(len(ids), -1, dtype=np.int64)
    manifest = []
    lookback = origins.LOOKBACK
    ranges = {}
    for snap in np.unique(first):
        select = first == snap
        lists = []
        for key, n in by_snap.get(snap, []):
            path = (
                raw / f"{sid}_stars.h5"
                if snap == 99
                else raw / "ids" / f"{snap}_{n.sid}.h5"
            )
            if path.exists():
                members = origins.read_members(path, n)
                lists.append((key, members))
                manifest.append([snap, n.sid, key, n.count, path.stat().st_size])
        found = match(ids[select], lists)
        host[select] = found
        local = np.full(len(found), -1, dtype=np.int64)
        for k in np.unique(found[found != -1]):
            trace(nodes, owners, k)
            d = owners[k]
            local[found == k] = d
            if d != -1:
                end = nodes[d]
                ranges[int(d)] = [
                    float(lookback[nodes[end.descendant].snap]),
                    float(lookback[end.snap]),
                ]
        donor[select] = local
    target = derived / f"origins_{sid}.h5"
    with h5py.File(target.with_suffix(".tmp"), "w") as f:
        for key, data in [
            ("particle_id", ids),
            ("host_node", host),
            ("donor_id", donor),
            ("first_snap", first),
        ]:
            f.create_dataset(key, data=data, compression="gzip", shuffle=True)
        f.attrs["merger_gyr"] = json.dumps(ranges)
        f.attrs["unmatched"] = (
            "host_node=-1 means unknown; donor_id=-1 and host_node>=0 means main"
        )
        f.create_dataset("checked_nodes", data=np.array(manifest, dtype=np.int64))
        f["checked_nodes"].attrs["columns"] = "snap,subfind_id,node,count,file_bytes"
    target.with_suffix(".tmp").replace(target)
    print(
        sid,
        len(manifest),
        mass[host == -1].sum() / mass.sum(),
        mass[donor != -1].sum() / mass.sum(),
        flush=True,
    )


if __name__ == "__main__":
    for sid in list(map(int, sys.argv[1:])) or IDS:
        assign(sid)
