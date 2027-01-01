"""Training extension only. Keep prior holdout and data paths intact."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import count_data as c
import label_count as lc
from source import ROOT

OUT = ROOT / "results/curve"
DATA = ROOT / "data/curve"
RAW = DATA / "raw"
DERIVED = DATA / "derived"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def candidates():
    old = {int(r["sid"]) for r in read(c.OUT / "selection.csv")} | {542816, 214458}
    old.update(int(r["sid"]) for r in read(ROOT / "results/size/pool.csv"))
    groups = {
        int(r["fof"])
        for r in read(ROOT / "splits/galaxies.csv")
        if int(r["sid"]) in old or r["split_or_exclusion"] == "dev"
    }
    for row in c.CANDIDATES:
        sid = int(row["sid"])
        if int(row["fof"]) in groups or c.split[sid] != "train":
            continue
        r = c.physical(sid)
        if 0.16 < r["frac"] < 0.65 and r["external"] < 0.05 and r["top"] > 0.65:
            yield dict(r, fof=int(row["fof"]))


def save(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup():
    for path in (OUT, RAW / "ids", DERIVED):
        path.mkdir(parents=True, exist_ok=True)
    rows = list(candidates())
    assert len(rows) == len({r["fof"] for r in rows}) == 394
    prior = c.raw
    c.raw = lc.raw = RAW
    lc.derived = DERIVED
    lc.OUT = OUT
    for r in rows:
        tree = prior / f"{r['sid']}_tree.h5"
        if tree.exists() and not (RAW / tree.name).exists():
            (RAW / tree.name).symlink_to(tree)
    return rows


def tree(i):
    c.fetch_root((i, "tree.h5"))
    q, _ = c.tree_proxy(i)
    return {
        "sid": i,
        "peak1": q[0],
        "peak2": q[1],
        "select": int(q[0] >= 0.76 or (q[0] + q[1] >= 0.75 and q[1] >= 0.20)),
    }


def label(i):
    target = OUT / f"label_{i}.json"
    initial = OUT / f"initial_{i}.json"
    with ThreadPoolExecutor(5) as pool:
        if not target.exists():
            lc.resolve(i, pool, 80 if initial.exists() else 0)
        if (
            json.loads(target.read_text())["decision"] == "unstable"
            and not initial.exists()
        ):
            target.rename(initial)
            lc.resolve(i, pool, 80)


if __name__ == "__main__":
    rows = setup()
    save("pool.csv", rows)
    results = []
    failed = []
    with ThreadPoolExecutor(4) as work, ThreadPoolExecutor(6) as trees:
        jobs = {
            trees.submit(tree, r["sid"]): r["sid"]
            for r in sorted(
                rows,
                key=lambda r: (not (RAW / f"{r['sid']}_tree.h5").exists(), -r["sid"]),
            )
        }
        labels = {}
        for job in as_completed(jobs):
            i = jobs[job]
            if job.exception():
                print("TREE_ERROR", i, type(job.exception()).__name__, flush=True)
                failed.append(i)
                continue
            r = job.result()
            results.append(r)
            if r["select"]:
                labels[work.submit(label, i)] = i
            print("TREE", len(results), len(labels), flush=True)
        save("screened.csv", sorted(results, key=lambda r: r["sid"]))
        for job in as_completed(labels):
            if job.exception():
                print(
                    "LABEL_ERROR",
                    labels[job],
                    type(job.exception()).__name__,
                    flush=True,
                )
                failed.append(labels[job])
    assert not failed, failed
