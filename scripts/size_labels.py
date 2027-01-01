"""Apply the previous particle-level decision to the untouched holdout."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import label_count as lc
from count_data import tree_proxy
from size_sample import OUT, RAW, setup


def run(sid):
    target = OUT / f"label_{sid}.json"
    if target.exists():
        return
    print("start", sid, flush=True)
    with ThreadPoolExecutor(6) as pool:
        lc.resolve(sid, pool)
        if json.loads(target.read_text())["decision"] == "unstable":
            target.rename(OUT / f"initial_{sid}.json")
            lc.resolve(sid, pool, 80)


if __name__ == "__main__":
    rows = setup()
    jobs = []
    for r in rows:
        sid = r["sid"]
        if not (RAW / f"{sid}_tree.h5").exists():
            continue
        q, _ = tree_proxy(sid)
        if q[0] >= 0.76 or (q[0] + q[1] >= 0.75 and q[1] >= 0.20):
            jobs.append(sid)
    print(len(jobs), flush=True)
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for job in [pool.submit(run, i) for i in reversed(jobs)]:
            if job.exception():
                print("FAIL", type(job.exception()).__name__, flush=True)
