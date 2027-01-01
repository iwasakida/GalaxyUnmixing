"""Compare held-aside visual morphology indicators with the relative rankings."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from grad_fetch import DATA, OUT, save
from scipy.stats import rankdata


def extract(folder):
    tables = []
    for name, sha in [
        ("MaNGA_gz-v2_0_1", "2d22cca3b4c06f8fc8d6d72892054e0e709512ee"),
        ("MaNGA_GZD_auto-v1_0_1", "af477c7519a688fa933899616e01845243468739"),
    ]:
        f = folder / f"{name}.fits"
        if not f.exists():
            f = folder / f"verified_{name}.fits"
        assert hashlib.sha1(f.read_bytes()).hexdigest() == sha
        t = fits.getdata(f)
        key = t["PLATEIFU"].astype(str)
        if "auto" in name:
            value = t["merging_merger_fraction"].astype(float)
            col = "GZD"
        else:
            odd = t["t06_odd_a14_yes_weighted_fraction"].astype(float)
            given = t["t08_odd_feature_a24_merger_weighted_fraction"].astype(float)
            value = np.where(
                odd == 0, 0, np.where((odd > 0) & (given >= 0), odd * given, np.nan)
            )
            col = "GZ2"
        table = pd.DataFrame({"plateifu": key, col: value})
        table = table[table.plateifu.isin(pd.read_csv(OUT / "manga.csv").plateifu)]
        assert table.plateifu.is_unique
        tables.append(table[table[col].between(0, 1)])
    tables[0].merge(tables[1], on="plateifu", how="outer").to_csv(
        DATA / "morphology.csv", index=False
    )


def main():
    if not (DATA / "morphology.csv").exists():
        extract(Path(sys.argv[1]))
    meta = pd.read_csv(DATA / "morphology.csv")
    rng = np.random.default_rng(489)
    output = []
    for key in ["radial", "full"]:
        d = pd.read_csv(OUT / f"{key}_catalog.csv").merge(
            meta, how="left", on="plateifu"
        )
        d.to_csv(OUT / f"{key}_with_zoo.csv", index=False)
        for col in ["GZ2", "GZD"]:
            for label, ok in [("all", d.quality == 1), ("supported", d.in_support)]:
                part = d.loc[ok].dropna(subset=[col])
                if len(part) < 10 or part[col].nunique() < 2:
                    continue
                a, b = [rankdata(part[k]) for k in ["mean_percentile", col]]
                a -= a.mean()
                b -= b.mean()
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                observed = a @ b / norm
                null = rng.permuted(np.tile(b, (20000, 1)), axis=1) @ a / norm
                output.append(
                    {
                        "features": key,
                        "survey": col,
                        "scope": label,
                        "n": len(a),
                        "rho": observed,
                        "p": (1 + (abs(null) >= abs(observed)).sum()) / 20001,
                    }
                )
    save(OUT / "zoo.csv", output)


if __name__ == "__main__":
    main()
