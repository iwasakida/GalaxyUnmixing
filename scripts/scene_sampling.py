"""Exploratory finite-population resampling from the independent MaNGA cohort."""

import numpy as np
import pandas as pd
from scene_eval import DEST, OUT, ROOT, real


def samples(x, n, rng):
    draws = []
    for _ in range(50):
        index = np.argpartition(rng.random((1000, len(x))), n - 1, axis=1)[:, :n]
        draws.append(x[index].mean(1))
    return np.concatenate(draws)


def run():
    small = real()
    large = pd.read_csv(OUT / "real.csv")[["plateifu", "median", "major_post"]].merge(
        pd.read_csv(ROOT / "data/reversal/scale.csv")[["plateifu", "fixed"]],
        validate="1:1",
    )
    assert not set(small.sid) & set(large.plateifu)
    rng = np.random.default_rng(2403)
    rows = []
    for key, k in [("image", "median"), ("catalog", "major_post")]:
        groups = [
            large.loc[large[k] == y, "fixed"].dropna().values * 100 for y in (1, 0)
        ]
        a, b = [
            small.loc[small[key] == y, "firefly"].dropna().values * 100 for y in (1, 0)
        ]
        val = a.mean() - b.mean()
        x, z = groups
        draw = samples(x, len(a), rng) - samples(z, len(b), rng)
        lo, hi = np.quantile(draw, [0.025, 0.975])
        boot = np.random.default_rng(2404)

        def resample(v, boot=boot):
            return boot.choice(v, (4000, len(v))).mean(1)

        gap = resample(a) - resample(b) - resample(x) + resample(z)
        gl, gh = np.quantile(gap, [0.025, 0.975])
        rows.append(
            {
                "small_pos": a.mean(),
                "small_neg": b.mean(),
                "large_pos": x.mean(),
                "large_neg": z.mean(),
                "gap_lo": gl,
                "gap_hi": gh,
                "label": key,
                "pos": len(x),
                "neg": len(z),
                "large": x.mean() - z.mean(),
                "small": val,
                "lo": lo,
                "hi": hi,
                "nonnegative": (draw >= 0).mean(),
                "above_small": (draw >= val).mean(),
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(DEST / "sampling.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    run()
