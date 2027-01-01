"""Aggregate cached DR17 FIREFLY mixtures. Preserve matching exclusions and provenance."""

import hashlib
import json

import numpy as np
import pandas as pd
from adapt_mock import DATA, ROOT, features, window
from astropy.coordinates import SkyCoord
from astropy.io import fits
from external_labels import DATA as EXT
from external_labels import cols, labels, one_to_one, strings


def classify(z):
    m = pd.read_fwf(
        EXT / "merger.txt",
        skiprows=85,
        header=None,
        names=list(cols),
        colspecs=[(l - 1, r) for l, r in cols.values()],
        dtype={"objid": str},
    )
    assert len(m) == 7669 and (m[["sn", "outlier", "seg"]] == 0).all().all()
    sky = SkyCoord(z.ra, z.dec, unit="deg")
    i, d, ok = one_to_one(sky, SkyCoord(m.mra, m.mdec, unit="deg"), 1)
    ds = sky.separation(SkyCoord(m.sra.iloc[i], m.sdec.iloc[i], unit="deg")).arcsec
    ok &= (
        ~m.objid.iloc[i].reset_index(drop=True).where(ok).duplicated(keep=False).values
    )
    ok &= ds <= 2
    z["sep_manga"] = d
    z["sep_sdss"] = ds
    z["objid"] = np.where(ok, m.objid.values[i], None)
    for k, v in labels(m).items():
        z[k] = np.where(ok, v.values[i], np.nan)
    t = fits.getdata(EXT / "manga_visual_morpho-2.0.1.fits", 1)
    vis = pd.DataFrame(
        {
            "plateifu": strings(t, "plateifu"),
            "mangaid": strings(t, "MANGAID"),
            "tidal": t["Tidal"].astype(int),
        }
    )
    return z.merge(vis, on=["plateifu", "mangaid"], how="left", validate="1:1")


def run():
    path = ROOT.parent / "GalaxyPhysicalTaxonomy/runs/scale-v1/radial_sfh"
    meta = ROOT.parent / "MaNGA_GasStellarMetallicity/raw/miles.fits"
    files = [
        path / "matched.parquet",
        path / "annuli.npz",
        meta,
        EXT / "merger.txt",
        EXT / "manga_visual_morpho-2.0.1.fits",
    ]
    (DATA / "inputs.json").write_text(
        json.dumps(
            {
                str(p.relative_to(ROOT.parent)): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in files
            },
            indent=2,
        )
    )
    z = pd.read_parquet(
        files[0],
        columns=["index", "plateifu", "mangaid", "psf_over_re", "mass", "z", "ba"],
    ).reset_index(drop=True)
    assert len(z) == z.mangaid.nunique() == 3443
    t = fits.getdata(meta, 1)[z["index"].values]
    for k in ["plateifu", "mangaid"]:
        assert np.array_equal(z[k], strings(t, k.upper()))
    z["ra"] = t["OBJRA"].astype(float)
    z["dec"] = t["OBJDEC"].astype(float)
    z["logM"] = z.mass - 2 * np.log10(0.7)
    old = pd.read_csv(ROOT / "results/history/real.csv")
    z["prior"] = z.mangaid.isin(old.mangaid)
    overlap = z.merge(old, on="mangaid")
    np.testing.assert_allclose(overlap.logM_x, overlap.logM_y, atol=0.001)
    with np.load(files[1]) as f:
        a, metal, w = f["ssp"].astype(float).transpose(2, 0, 1)
        assert (
            np.isfinite(a + metal + w).all()
            and (w >= 0).all()
            and np.allclose(w.sum(1), 1, atol=0.00012)
        )
        age = 10 ** np.clip(a, -5, 3)
        bins = pd.DataFrame(
            {
                k: (w * v).sum(1)
                for k, v in zip(
                    ["age", "Z", "young", "mid"],
                    [a, metal, age <= 0.100001, window(age)],
                )
            }
        )
        bins["index"] = f["galaxy"]
        bins["outer"] = f["radius"] > 1
    group = bins.groupby(["index", "outer"])
    counts = group.size().unstack().reindex(z["index"]).fillna(0)
    z[["inner_n", "outer_n"]] = counts.values
    a, b = [
        group.mean().xs(flag, level=1).reindex(z["index"]).values
        for flag in [False, True]
    ]
    for k, v in features(a.T, b.T).items():
        z[k] = v
    z = classify(z)
    z["wide"] = (~z.prior) & (z.inner_n >= 3) & (z.outer_n >= 3) & (z.psf_over_re <= 1)
    z["main"] = z.wide & z.logM.between(10.38, 11.4)
    print(z[["prior", "wide", "main"]].sum())
    for g in ["main", "wide"]:
        q = z[z[g]]
        print(
            g,
            q[["major_post", "major_all", "any_post", "any_all", "tidal"]].agg(
                ["count", "sum"]
            ),
        )
    z.to_csv(DATA / "real.csv", index=False)


if __name__ == "__main__":
    run()
