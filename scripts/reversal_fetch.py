"""Cache DR17 FIREFLY rows for the main Step 21 comparison."""

from concurrent.futures import ThreadPoolExecutor

import history_fetch as hf
import pandas as pd

if __name__ == "__main__":
    hf.DATA = hf.ROOT / "data/reversal"
    d = (
        pd.read_csv(hf.ROOT / "data/adapt/real.csv")
        .query("main")
        .dropna(subset=["major_post"])
    )
    jobs = list(zip(d["index"], d.plateifu))
    assert len(jobs) == 377
    with ThreadPoolExecutor(7) as pool:
        for _ in range(3):
            list(pool.map(hf.extract, jobs))
    assert all((hf.DATA / f"{p}.npz").is_file() for _, p in jobs)
