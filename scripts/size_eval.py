"""Frozen evaluation. No hyperparameter selection on holdout objects."""

import argparse
import csv
import hashlib
import json

import count_data as c
import numpy as np
from scipy.stats import binomtest
from size_features import match, predict, record
from size_sample import DERIVED, OUT, RAW, ROOT, setup
from sklearn.metrics import roc_auc_score


def save(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(train, test, cont=False):
    assert not set(train[:, 0]) & set(test[:, 0])
    assert len(np.unique(test[:, 0])) == len(test)
    y = test[:, 1]
    pred = predict(train, test, cont)
    prefix = "peak" if cont else "count"
    save(
        prefix + "_predictions.csv",
        [
            dict(
                sid=int(row[0]),
                split=c.split[int(row[0])],
                target=row[1],
                logM=row[2],
                logD=row[3],
                logR=row[4],
                **{k: v[i] for k, v in pred.items()},
            )
            for i, row in enumerate(test)
        ],
    )
    groups = {"all": np.arange(len(y))[:, None]}
    if not cont:
        pairs = match(test)
        if len(pairs):
            groups["matched"] = pairs
            save(
                "pairs.csv",
                [
                    {
                        "one": int(test[i, 0]),
                        "two": int(test[j, 0]),
                        "delta_M": test[j, 2] - test[i, 2],
                        "delta_D": test[j, 3] - test[i, 3],
                        "delta_R": test[j, 4] - test[i, 4],
                    }
                    for i, j in pairs
                ],
            )
    metrics = []
    for group, idx in groups.items():
        truth = y[idx].ravel()
        rng = np.random.default_rng(46)
        bootstrap = rng.integers(len(idx), size=(10000, len(idx)))
        loss = {}
        for name, p in pred.items():
            scores = p[idx].ravel()
            errors = abs(scores - truth) ** (1 if cont else 2)
            loss[name] = errors.reshape(idx.shape).mean(1)
            row = {
                "sample": group,
                "n": len(truth),
                "model": name,
                "loss": errors.mean(),
            }
            if not cont:
                row.update(
                    auc=roc_auc_score(truth, scores),
                    accuracy=np.mean((scores >= 0.5) == truth),
                    wins="",
                    p_binomial="",
                )
                if group == "matched":
                    hits = int(np.sum(p[idx[:, 1]] > p[idx[:, 0]]))
                    n = int(np.sum(p[idx[:, 1]] != p[idx[:, 0]]))
                    row.update(
                        wins=hits, p_binomial=binomtest(hits, n).pvalue if n else 1.0
                    )
            for ref in ["control", "radial"]:
                delta = loss[ref] - loss[name] if ref in loss else None
                keys = [ref + "_" + s for s in ("gain", "low", "high")]
                row.update(dict.fromkeys(keys, ""))
                if delta is not None and ref != name:
                    row.update(
                        zip(
                            keys,
                            [
                                delta.mean(),
                                *np.quantile(delta[bootstrap].mean(1), [0.025, 0.975]),
                            ],
                        )
                    )
            metrics.append(row)
    save(prefix + "_metrics.csv", metrics)


def main(cont):
    old = c.raw
    train_ids = [
        int(r["sid"])
        for r in csv.DictReader((c.OUT / "selection.csv").open())
        if r["split"] == "train" and (cont or r["decision"] in ("one", "two"))
    ]
    train = np.stack(
        [
            record(i, c.derived, c.OUT, c.tree_proxy(i)[0][1] if cont else None)
            for i in train_ids
        ]
    )
    rows = setup()
    assert old != c.raw
    assert rows == [
        {k: type(r[k])(v) for k, v in s.items()}
        for r, s in zip(rows, csv.DictReader((OUT / "pool.csv").open()), strict=True)
    ]
    assert len({r["fof"] for r in rows}) == len(rows)
    all_ids = [r["sid"] for r in rows]
    assert all((RAW / f"{sid}_tree.h5").exists() for sid in all_ids)
    proxy = {i: c.tree_proxy(i)[0] for i in all_ids}
    if not cont:
        ids = [
            i
            for i, q in proxy.items()
            if q[0] >= 0.76 or (q[0] + q[1] >= 0.75 and q[1] >= 0.20)
        ]
        labels = [json.loads((OUT / f"label_{i}.json").read_text()) for i in ids]
        save("selection.csv", labels)
        ids = [r["sid"] for r in labels if r["decision"] in ("one", "two")]
    else:
        ids = all_ids
    config = {
        "train": train_ids,
        "test": ids,
        "sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                ROOT / "SIZE_PROTOCOL.md",
                OUT / "pool.csv",
                *sorted((ROOT / "scripts").glob("size_*.py")),
            ]
        },
    }
    (OUT / ("peak_frozen.json" if cont else "count_frozen.json")).write_text(
        json.dumps(config, indent=2)
    )
    test = np.stack(
        [record(i, DERIVED, OUT, proxy[i][1] if cont else None) for i in ids]
    )
    evaluate(train, test, cont)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--peak", action="store_true")
    main(parser.parse_args().peak)
