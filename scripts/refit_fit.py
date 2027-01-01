"""Fit fixed physical annuli with the same template grid as Step 19."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from history_fit import GOOD, W, infer, vac_to_air
from refit_fetch import DATA, plan


def fit(r, threshold=0.98, prefix="fit_"):
    pid, z = r
    path = DATA / f"{pid}.npz"
    dest = DATA / f"{prefix}{pid}.npz"
    if dest.exists() or not path.exists():
        return
    weights = []
    counts = []
    with np.load(path) as f:
        wave = vac_to_air(f["wave"] / (1 + z))
        assert wave[0] < W[0] and wave[-1] > W[-1]
        for flux, cov in zip(f["flux"], f["coverage"]):
            y = np.interp(W, wave, flux)
            good = (
                GOOD & (np.interp(W, wave, cov) > threshold) & (y > 0) & np.isfinite(y)
            )
            counts.append(good.sum())
            weights.append(infer(y, good) if counts[-1] >= 800 else np.full(24, np.nan))
    np.savez_compressed(dest, weights=weights, counts=counts)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(
            pool.map(fit, plan()[["plateifu", "z"]].itertuples(index=False, name=None))
        )
