"""Cross-check every new origin manifest, mass map and learning split."""

import json
from collections import Counter

import h5py
from curve_data import DERIVED, OUT, RAW, read


def audit():
    labels = read(OUT / "selection.csv")
    cfg = json.loads((OUT / "frozen.json").read_text())
    train = set(cfg["old"] + cfg["new"])
    assert train.isdisjoint(cfg["test"])
    assert len(labels) == len(list(OUT.glob("label_*.json")))
    ids = set()
    errors = []
    for row in labels:
        sid = int(row["sid"])
        with h5py.File(DERIVED / f"origins_{sid}.h5") as f:
            for snap, i, _, _, size in f["checked_nodes"][:]:
                if snap == 99:
                    continue
                path = RAW / "ids" / f"{snap}_{i}.h5"
                assert path.stat().st_size == size
                ids.add(path)
        with h5py.File(DERIVED / f"maps_{sid}.h5") as f:
            assert f.attrs["sid"] == sid
            for plane in ("xy", "yz", "zx"):
                mass = f[plane + "/input"][0].sum() * (f.attrs["radius_kpc"] / 32) ** 2
                errors.append(abs(mass / float(row["M"]) - 1))
    assert max(errors) < 1e-9 and ids == set((RAW / "ids").glob("*.h5"))
    counts = Counter()
    for r in read(OUT / "members.csv"):
        group = set(map(int, r["ids"].split()))
        assert group <= train and len(group) == int(r["n"])
        if int(r["seed"]) >= 0:
            counts[len(group)] += 1
    assert counts[len(train)] == 1 and all(
        v == 100 for n, v in counts.items() if n < len(train)
    )
    report = {
        "decisions": dict(Counter(r["decision"] for r in labels)),
        "train": len(train),
        "draws": dict(counts),
        "nodes": len(ids),
        "stars": sum(int(r["scope_stars"]) for r in labels),
        "maps": len(errors),
        "max_mass_error": max(errors),
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    audit()
