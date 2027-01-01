"""Hold galaxies fixed across measurement, weighting and radial changes."""

import numpy as np
import pandas as pd
from adapt_real import DATA as PRIOR
from history_fit import ROOT, jobs, window
from scipy.integrate import quad

DATA = ROOT / "data/reversal"
OUT = ROOT / "results/reversal"
CACHE = ROOT.parent / "GalaxyPhysicalTaxonomy/runs/scale-v1"


def fractions(ssp):
    a, _, w = ssp.astype(float).transpose(2, 0, 1)
    good = (
        np.isfinite(ssp).all((1, 2)) & (w >= 0).all(1) & (abs(w.sum(1) - 1) < 0.00011)
    )
    return np.where(good, (w * window(10 ** np.clip(a, -5, 3))).sum(1), np.nan)


def paired(d):
    with np.load(CACHE / "sfh_models/paired.npz") as h:
        ids = h["galaxy"]
        ring = h["radius"] > 1
        for j, k in enumerate(["miles", "mastar"]):
            f = fractions(h[k])
            assert np.isfinite(f).all()
            for weight, w in [
                ("equal", np.ones_like(f)),
                ("area", h["area"]),
                ("mass", 10.0 ** h["logmass"][:, j].astype(float)),
            ]:
                means = []
                for b in [False, True]:
                    use = ring == b
                    num = np.bincount(ids[use], (w * f)[use], minlength=10735)
                    den = np.bincount(ids[use], w[use], minlength=10735)
                    means.append(
                        np.divide(
                            num, den, out=np.full_like(num, np.nan), where=den > 0
                        )[d["index"]]
                    )
                d[k + "_" + weight] = np.mean(means, axis=0)
    return d


def scale(z):
    return (
        299792.458
        / 70
        * 1000
        / (1 + z)
        / 206264.806
        * quad(lambda x: 1 / np.sqrt(0.3 * (1 + x) ** 3 + 0.7), 0, z)[0]
    )


def rings(path, kpc, index=None):
    with np.load(path) as h:
        if index is not None:
            assert int(h["index"]) == index
        g = h["geo"]
        f = fractions(h["ssp"].reshape(-1, 8, 3))
    d = np.hypot(g[:, 1], g[:, 2]) * kpc
    valid = (g[:, 0] >= 0) & np.isfinite(f)
    result = {}
    for name, r, lo, hi in [
        ("in", d, 0, 2),
        ("out", d, 2, 4),
        ("rel_in", g[:, 3], 0.3, 0.6),
        ("rel_out", g[:, 3], 1.2, 1.5),
    ]:
        mask = valid & (r >= lo) & (r < hi)
        result[name + "_bins"] = mask.sum()
        result[name] = f[mask].mean() if mask.sum() >= 3 else np.nan
    result["fixed"] = (result["in"] + result["out"]) / 2
    result["relative"] = (result["rel_in"] + result["rel_out"]) / 2
    return result


def build():
    d = (
        pd.read_csv(PRIOR / "real.csv", dtype={"objid": str})
        .query("main")
        .reset_index(drop=True)
    )
    extra = [
        "sersic",
        "bpt_sf",
        "dn4000_inner",
        "dn4000_outer",
        "ha_ew_inner",
        "ha_ew_outer",
        "hdelta_a_inner",
        "hdelta_a_outer",
    ]
    cov = pd.read_parquet(
        CACHE / "radial_sfh/matched.parquet", columns=["index", "mangaid", *extra]
    )
    d = paired(d.merge(cov, on=["index", "mangaid"], validate="1:1"))
    assert len(d) == 1340
    d["ha_in"] = np.log1p(d.ha_ew_inner)
    d["ha_out"] = np.log1p(d.ha_ew_outer)
    d["inner"] = d.fitmean + d.fitgrad / 2
    d["outer"] = d.fitmean - d.fitgrad / 2
    d.to_csv(DATA / "main.csv", index=False)
    h = ROOT / "results/history"
    old = (
        pd.read_csv(h / "real.csv")
        .merge(
            pd.read_csv(ROOT / "results/external/labels.csv")[
                ["plateifu", "major_post"]
            ],
            validate="1:1",
        )
        .dropna(subset=["major_post"])
        .reset_index(drop=True)
    )
    units = {r["plateifu"]: r["kpc_arcsec"] for r in jobs()}
    old = pd.concat(
        [
            old[["plateifu", "mangaid", "major_post", "fitmean", "altmean"]],
            pd.DataFrame(
                [
                    rings(ROOT / f"data/history/{pid}.npz", units[pid])
                    for pid in old.plateifu
                ]
            ),
        ],
        axis=1,
    )
    np.testing.assert_allclose(old.fixed, old.altmean, atol=0.00001)
    old.to_csv(DATA / "legacy.csv", index=False)
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    x = (
        pd.read_csv(PRIOR / "mock.csv")
        .query("psf==0.5")
        .groupby("sid")
        .mean(numeric_only=True)
    )
    fixed = (
        pd.read_csv(h / "mock.csv")
        .groupby("sid")[["fitmean", "altmean"]]
        .mean()
        .rename(columns={"fitmean": "ppxf", "altmean": "fixed"})
    )
    s = g.merge(
        x[["fitmean", "fitgrad", "youngmean", "age", "Z"]], on="sid", validate="1:1"
    ).merge(fixed, on="sid", validate="1:1")
    assert len(s) == s.fof.nunique() == 420
    s["major_post"] = (s.mu2 >= 0.25).astype(int)
    s.to_csv(DATA / "sim.csv", index=False)
    print(len(old), old.relative.count(), d.mastar_equal.count())


def fixed():
    d = (
        pd.read_csv(DATA / "main.csv")
        .dropna(subset=["major_post"])
        .reset_index(drop=True)
    )
    r = pd.DataFrame(
        [
            rings(DATA / f"{p}.npz", scale(z), i)
            for i, p, z in zip(d["index"], d.plateifu, d.z)
        ]
    )
    print(
        "complete",
        r.fixed.count(),
        r.relative.count(),
        (r.relative - d.fitmean).abs().max(),
    )
    np.testing.assert_allclose(r.relative, d.fitmean, atol=1e-5)
    pd.concat([d[["plateifu", "major_post", "fitmean"]], r], axis=1).to_csv(
        DATA / "scale.csv", index=False
    )


if __name__ == "__main__":
    build()
    fixed()
