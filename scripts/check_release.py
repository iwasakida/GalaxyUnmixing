"""Verify the main point estimates from the public CSVs with Python alone."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results/refit"


def read(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare(data, group, label, field, summary):
    a, b = [[r for r in data if float(r[label]) == k] for k in (1, 0)]
    row = summary[group, label, field]
    assert (len(a), len(b)) == (int(float(row["pos"])), int(float(row["neg"])))
    delta = 100 * (mean(float(r[field]) for r in a) - mean(float(r[field]) for r in b))
    assert isclose(
        delta, float(row["value"]), abs_tol=1e-6 if field == "score" else 1e-8
    )
    auc = mean(
        (i > j) + 0.5 * (i == j)
        for i in map(float, (x[field] for x in a))
        for j in (float(x[field]) for x in b)
    )
    assert isclose(auc, float(row["auc_value"]), abs_tol=1e-8)
    print(group, label, field, f"difference={delta:+.2f} pp, AUC={auc:.3f}")


def main():
    summary = {(r["group"], r["label"], r["field"]): r for r in read("summary.csv")}
    sim = read("sim.csv")
    selected = [r for r in sim if r["image"]]
    assert len(sim) == 1260 and len({r["sid"] for r in sim}) == 420
    assert len(selected) == 565 and len({r["sid"] for r in selected}) == 277
    for label in ("tree", "image"):
        for field in ("ppxf", "score"):
            compare(selected, "selected", label, field, summary)
    obs = read("observed.csv")
    paired = [r for r in obs if r["quality"] == "True"]
    assert len(obs) == 377 and len(paired) == 371
    for field in ("fixed", "ppxf", "score"):
        compare(paired, "paired", "major_post", field, summary)
    for t in (paired, sim):
        assert all(
            isclose(
                float(r["ppxf"]), (float(r["p0"]) + float(r["p1"])) / 2, abs_tol=1e-9
            )
            for r in t
        )
    print("Verified release tables.")


if __name__ == "__main__":
    main()
