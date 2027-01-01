"""Pre-fetch z=0 particles separately from the birth-node queue."""

from concurrent.futures import ThreadPoolExecutor

from count_data import fetch_root
from size_sample import setup

if __name__ == "__main__":
    rows = setup()
    with ThreadPoolExecutor(4) as pool:
        jobs = [
            pool.submit(fetch_root, (r["sid"], kind))
            for r in rows
            for kind in ["stars.h5", "info.json"]
        ]
        for i, job in enumerate(jobs):
            print(i, len(jobs), type(job.exception()).__name__, flush=True)
