"""Repeated nested, stratified learning curves for the frozen size experiment."""

import hashlib
import json

import numpy as np
from curve_data import DERIVED, OUT, ROOT, candidates, read, save
from size_features import predict, record
from sklearn.metrics import roc_auc_score

OLD = ROOT / "results/count"
HOLD = ROOT / "results/size"


def datasets():
    pool = read(OUT / "pool.csv")
    assert [int(r["sid"]) for r in pool] == [r["sid"] for r in candidates()]
    screen = read(OUT / "screened.csv")
    assert len(screen) == len(pool) == 394
    assert {r["sid"] for r in screen} == {r["sid"] for r in pool}
    labels = [
        json.loads((OUT / f"label_{r['sid']}.json").read_text())
        for r in screen
        if int(r["select"])
    ]
    save("selection.csv", labels)
    fixed = json.loads((HOLD / "count_frozen.json").read_text())
    old = fixed["train"]
    extra = [r["sid"] for r in labels if r["decision"] in ("one", "two")]
    test = fixed["test"]
    ids = old + extra + test
    fof = {int(r["sid"]): int(r["fof"]) for r in read(ROOT / "splits/galaxies.csv")}
    assert len(old) == 25 and len(test) == 55 and len({fof[i] for i in ids}) == len(ids)
    assert all(r["split"] == "train" for r in labels)
    cfg = {
        "old": old,
        "new": extra,
        "test": test,
        "hashes": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                ROOT / "CURVE_PROTOCOL.md",
                ROOT / "scripts/size_features.py",
                ROOT / "scripts/curve_data.py",
                ROOT / "scripts/curve_eval.py",
                OUT / "pool.csv",
                OUT / "screened.csv",
                OUT / "selection.csv",
                HOLD / "count_frozen.json",
            ]
        },
    }
    (OUT / "frozen.json").write_text(json.dumps(cfg, indent=2))
    return (
        np.stack(
            [record(i, ROOT / "data/count/derived", OLD) for i in old]
            + [record(i, DERIVED, OUT) for i in extra]
        ),
        np.stack([record(i, ROOT / "data/size/derived", HOLD) for i in test]),
    )


def subsets(y):
    n = len(y)
    for seed in range(46, 146):
        rng = np.random.default_rng(seed)
        a, b = [rng.permutation(np.flatnonzero(y == v)) for v in (0, 1)]
        for k in [10, *range(25, n, 25)]:
            j = round(len(b) * k / n)
            idx = np.r_[a[: k - j], b[:j]]
            assert len(idx) == k and 0 < j < k
            yield seed, idx
    yield 0, np.arange(n)


def intervals(y, preds):
    rng = np.random.default_rng(46)
    draws = [
        rng.choice(ix, size=(10000, len(ix)))
        for ix in [np.flatnonzero(y == v) for v in (0, 1)]
    ]
    ix = np.column_stack(draws)
    losses = {k: ((np.asarray(v) - y) ** 2).mean(axis=0) for k, v in preds.items()}
    rows = []
    for ref, end in [
        ("draw25", "full"),
        ("old25", "full"),
        ("control", "full"),
        ("radial", "full"),
        ("control25", "control"),
        ("radial25", "radial"),
    ]:
        diff = losses[ref] - losses[end]
        lo, hi = np.quantile(diff[ix].mean(axis=1), [0.025, 0.975])
        rows.append(
            {"reference": ref, "end": end, "gain": diff.mean(), "low": lo, "high": hi}
        )
    return rows


def run(train, test):
    y = test[:, 1]
    scores = []
    members = []
    predictions = []
    comparisons = {}
    previous = read(HOLD / "count_predictions.csv")
    assert [int(r["sid"]) for r in previous] == test[:, 0].tolist()
    for seed, idx in [(-1, np.arange(25)), *subsets(train[:, 1])]:
        sub = train[idx]
        n = len(idx)
        members.append(
            {
                "seed": seed,
                "n": n,
                "two": int(sub[:, 1].sum()),
                "ids": " ".join(map(str, sub[:, 0].astype(int))),
            }
        )
        for model, p in predict(sub, np.vstack([test, sub])).items():
            prob, fit = p[: len(test)], p[len(test) :]
            if seed == -1:
                np.testing.assert_allclose(
                    prob, [float(r[model]) for r in previous], atol=1e-10
                )
            if n == 25 or seed == 0:
                key = {
                    "control": "control",
                    "radial": "radial",
                    "spatial": "full" if seed == 0 else "draw",
                }[model]
                if seed == -1:
                    key = "old" if model == "spatial" else "old_" + model
                comparisons.setdefault(key + ("25" if n == 25 else ""), []).append(prob)
            scores.append(
                {
                    "seed": seed,
                    "n": n,
                    "model": model,
                    "brier": np.mean((y - prob) ** 2),
                    "auc": roc_auc_score(y, prob),
                    "train_brier": np.mean((sub[:, 1] - fit) ** 2),
                    "train_auc": roc_auc_score(sub[:, 1], fit),
                }
            )
            predictions.append(
                {
                    "seed": seed,
                    "n": n,
                    "model": model,
                    **{str(int(i)): v for i, v in zip(test[:, 0], prob)},
                }
            )
    save("members.csv", members)
    save("runs.csv", scores)
    save("predictions.csv", predictions)
    save("gains.csv", intervals(y, comparisons))
    summary = []
    for n in sorted({r["n"] for r in scores}):
        for model in ["control", "radial", "spatial"]:
            rows = [
                r
                for r in scores
                if r["n"] == n and r["model"] == model and r["seed"] != -1
            ]
            row = {"n": n, "model": model, "runs": len(rows)}
            for metric in ["brier", "auc", "train_brier", "train_auc"]:
                v = [r[metric] for r in rows]
                row[metric] = np.mean(v)
                row[metric + "_p10"], row[metric + "_p90"] = np.quantile(v, [0.1, 0.9])
            summary.append(row)
    save("curve.csv", summary)


if __name__ == "__main__":
    run(*datasets())
