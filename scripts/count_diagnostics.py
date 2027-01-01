"""Small-sample diagnostics on frozen predictions. No fitting or model selection."""

import csv
import hashlib
import json
from itertools import product

import h5py
import numpy as np
from count_data import OUT, derived, save
from sklearn.metrics import roc_auc_score

folder = OUT / "final"
frozen = json.loads((folder / "frozen.json").read_text())
records = []
hashes = set()
for part, group in frozen["ids"].items():
    for idx, sid in enumerate(group):
        r = json.loads((OUT / f"label_{sid}.json").read_text())
        assert r["decision"] == ("one", "two")[idx % 2]
        with h5py.File(derived / f"maps_{sid}.h5") as f:
            for v in ("xy", "yz", "zx"):
                h = hashlib.sha256(f[v + "/input"][:].tobytes()).hexdigest()
                assert h not in hashes
                hashes.add(h)
        records.append(
            {
                k: r[k]
                for k in [
                    "sid",
                    "split",
                    "decision",
                    "M",
                    "D",
                    "rhalf",
                    "q1",
                    "q2",
                    "unknown",
                ]
            }
            | {"pair": idx // 2}
        )
save("matched.csv", records)
with (folder / "predictions.csv").open() as stream:
    rows = list(csv.DictReader(stream))
out = []
for part in ("validation", "test"):
    ids = frozen["ids"][part]
    truth = np.arange(len(ids)) % 2
    for method in sorted({r["method"] for r in rows}):
        prob = np.array(
            [
                np.mean(
                    [
                        float(r["mean"])
                        for r in rows
                        if r["method"] == method
                        and r["split"] == part
                        and int(r["sid"]) == sid
                    ]
                )
                for sid in ids
            ]
        )
        observed = roc_auc_score(truth, prob)
        swapped = []
        for signs in product([0, 1], repeat=len(ids) // 2):
            swapped.append(roc_auc_score(truth ^ np.repeat(signs, 2), prob))
        out.append(
            {
                "split": part,
                "method": method,
                "mean_auc": observed,
                "min_prob": prob.min(),
                "max_prob": prob.max(),
                "accuracy_at_half": np.mean((prob >= 0.5) == truth),
                "correct_order_pairs": int((prob[1::2] > prob[::2]).sum()),
                "assignments": len(swapped),
                "fraction_at_least_observed": np.mean(np.asarray(swapped) >= observed),
            }
        )
save("permutation_audit.csv", out)
print("unique maps", len(hashes))
