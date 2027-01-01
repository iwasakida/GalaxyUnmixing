"""Choose targets by historical branch prominence before any training metrics exist."""

import csv
from itertools import product

import numpy as np
from count_data import OUT, physical, raw, save, tree_proxy


def priorities():
    rows = []
    with (OUT / "trees.csv").open() as source:
        samples = list(csv.DictReader(source))
    for sample in samples:
        sid = int(sample["sid"])
        if not (raw / f"{sid}_tree.h5").exists():
            continue
        r = physical(sid)
        q, nodes = tree_proxy(sid)
        r.update(
            peak1=q[0],
            peak2=q[1],
            peak3=q[2],
            epoch1=nodes[0].snap,
            epoch2=nodes[1].snap if len(nodes) > 1 else -1,
        )
        rows.append(r)
    save("screened.csv", rows)
    for split in ["train", "validation", "test"]:
        group = [r for r in rows if r["split"] == split]
        one = [r for r in group if r["peak1"] > 0.80]
        two = [r for r in group if r["peak1"] + r["peak2"] > 0.78 and r["peak2"] > 0.22]
        candidates = []
        for a, b in product(one, two):
            delta = np.hypot(a["logm"] - b["logm"], a["logd"] - b["logd"])
            # Prefer a similar merger epoch in the two groups if possible.
            cost = (
                delta
                + 0.5 * (2 - a["peak1"] - b["peak1"] - b["peak2"])
                + 0.001 * abs(a["epoch1"] - b["epoch1"])
                + 0.5 * max(0, 0.33 - b["peak2"])
            )
            candidates.append((cost, a, b))
        used = set()
        print(split, len(one), len(two))
        for cost, a, b in sorted(candidates, key=lambda x: x[0]):
            if a["sid"] in used or b["sid"] in used:
                continue
            used.update([a["sid"], b["sid"]])
            print(
                a["sid"],
                b["sid"],
                round(cost, 3),
                *(
                    round(r[k], 2)
                    for r in (a, b)
                    for k in ["logm", "logd", "peak1", "peak2"]
                ),
            )


if __name__ == "__main__":
    priorities()
