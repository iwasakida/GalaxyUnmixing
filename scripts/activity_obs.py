"""Dust-corrected H-alpha activity in the Step 17 apertures."""

import numpy as np
import pandas as pd
from activity_fetch import DATA, OUT
from common_fetch import RES, geometry, plan


def classify(f, iv, mask, ew, ewmask):
    ha, hb, oi, ni = f
    good = (mask == 0) & (iv > 0) & np.isfinite(f) & np.isfinite(iv)
    sn = f * np.sqrt(iv.clip(0))
    valid = good[0] & (ewmask == 0) & np.isfinite(ew)
    emit = valid & (sn[0] >= 3) & (ew >= 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log10(ni / ha)
        y = np.log10(oi / hb)
        sf = (x < 0.05) & (y < 1.3 + 0.61 / (x - 0.05))
    reliable = (good & (sn >= 3)).all(0)
    return valid, emit, emit & reliable & sf, emit & (~reliable | sf)


def measure(r):
    pid = r["plateifu"]
    _, d, ok, t, kpc = geometry(r)
    with np.load(DATA / f"{pid}.npz") as q:
        assert q["EMLINE_GFLUX"].shape[1:] == d.shape and np.allclose(
            [q["cx"], q["cy"]], [t["cx"], t["cy"]]
        )
        f, iv, mask = [
            q[k].astype(float)
            for k in ["EMLINE_GFLUX", "EMLINE_GFLUX_IVAR", "EMLINE_GFLUX_MASK"]
        ]
        valid, emit, strict, main = classify(f, iv, mask, q["ew"], q["ew_mask"])
        row = {
            k: q[k].item() for k in ["mangaid", "dap", "drp", "sha256", "url", "nbytes"]
        }
    ha, hb = f[:2]
    dl = kpc * 206264.806 * (1 + r["z"]) ** 2 * 3.08567758e21
    factor = 5.5e-42 * 4 * np.pi * dl**2 * 1e-17
    for i, ring in enumerate([ok & (d < 2), ok & (d >= 2) & (d < 4)]):
        row[f"cov{i}"] = valid[ring].mean()
        for key, select in [("ha", main), ("strict", strict), ("ew", emit)]:
            use = ring & select
            both = use & (mask[1] == 0) & (iv[1] > 0) & np.isfinite(hb)
            ratio = ha[both].sum() / hb[both].sum() if hb[both].sum() > 0 else 2.86
            correction = np.clip(
                (max(ratio, 2.86) / 2.86) ** (2.53 / (3.61 - 2.53)), 1, 10
            )
            row[f"{key}{i}"] = factor * ha[use].sum() * correction
            if key == "ha":
                row[f"corr{i}"] = correction
                row[f"raw{i}"] = factor * ha[use].sum()
                row[f"pixels{i}"] = use.sum()
    return {
        "plateifu": pid,
        "logM": r["log_mstar"],
        "density_contrast": r["density_contrast"],
        **row,
    }


if __name__ == "__main__":
    q = pd.DataFrame([measure(r) for r in plan()])
    a = pd.read_csv(RES / "pairs.csv").copy()
    for k in ["age", "Z", "dn", "light"]:
        a[k] = a["real8p6_" + k]
    q = q.merge(
        a[["plateifu", "sid", "age", "Z", "dn", "light"]],
        on="plateifu",
        validate="one_to_one",
    )
    assert len(q) == 162 and q.mangaid.is_unique
    q.to_csv(OUT / "real.csv", index=False)
