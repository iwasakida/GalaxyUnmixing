"""Re-fit the attenuated spectra with identical Step 19 masks and noise."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from history_fit import ROOT, jobs, run

DEST = ROOT / "data/scene"


def fit(task):
    r, av = task
    run(dict(r, original=False), DEST / "spectral", av)


if __name__ == "__main__":
    (DEST / "spectral").mkdir(exist_ok=True)
    inputs = pd.read_csv(DEST / "inputs.csv").sort_values("view")
    with ProcessPoolExecutor(5) as pool:
        for i, _ in enumerate(
            pool.map(
                fit,
                [
                    (r, inputs.loc[inputs.sid == r["sid"], ["av0", "av1"]].values)
                    for r in jobs()
                ],
            ),
            1,
        ):
            if i % 50 == 0:
                print(i, flush=True)
