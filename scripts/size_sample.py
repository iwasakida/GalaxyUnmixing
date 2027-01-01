"""Independent extension of stage 5, keeping all previous data immutable."""

import csv
from concurrent.futures import ThreadPoolExecutor

import count_data as c
import label_count as lc
from source import ROOT

OUT = ROOT / "results/size"
DATA = ROOT / "data/size"
RAW = DATA / "raw"
DERIVED = DATA / "derived"


def candidates():
    old = {int(r["sid"]) for r in csv.DictReader((c.OUT / "selection.csv").open())}
    old.update([542816, 214458])
    groups = {
        int(r["fof"])
        for r in csv.DictReader((ROOT / "splits/galaxies.csv").open())
        if int(r["sid"]) in old or r["split_or_exclusion"] == "dev"
    }
    for row in c.CANDIDATES:
        sid = int(row["sid"])
        if int(row["fof"]) in groups or c.split[sid] == "train":
            continue
        r = c.physical(sid)
        if 0.16 < r["frac"] < 0.65 and r["external"] < 0.05 and r["top"] > 0.65:
            yield dict(r, fof=int(row["fof"]))


def setup():
    for path in [OUT, RAW / "ids", DERIVED]:
        path.mkdir(exist_ok=True, parents=True)
    rows = list(candidates())
    prior = c.raw
    c.raw = lc.raw = RAW
    lc.derived = DERIVED
    lc.OUT = OUT
    for r in rows:
        tree = prior / f"{r['sid']}_tree.h5"
        if tree.exists() and not (RAW / tree.name).exists():
            (RAW / tree.name).symlink_to(tree)
    return rows


if __name__ == "__main__":
    rows = setup()
    with (OUT / "pool.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with ThreadPoolExecutor(7) as pool:
        for i, _ in enumerate(
            pool.map(c.fetch_root, [(r["sid"], "tree.h5") for r in rows])
        ):
            print(i + 1, len(rows), flush=True)
