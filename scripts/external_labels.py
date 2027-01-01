"""External image classifications, with explicit exclusions and two coordinate checks."""

import hashlib
import json

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from history_fetch import ROOT

DATA = ROOT / "data/external"
OUT = ROOT / "results/external"
cols = {
    "seq": (1, 4),
    "objid": (6, 24),
    "mra": (26, 34),
    "mdec": (36, 44),
    "sra": (46, 65),
    "sdec": (67, 85),
    "sn": (87, 87),
    "outlier": (89, 89),
    "seg": (91, 91),
    "major": (116, 137),
    "minor": (639, 660),
    "maj_early": (208, 229),
    "maj_late": (292, 313),
    "maj_post": (547, 568),
    "min_early": (731, 752),
    "min_late": (823, 844),
    "min_post": (1075, 1096),
}


def labels(m):
    stages = m[
        ["maj_early", "maj_late", "maj_post", "min_early", "min_late", "min_post"]
    ]
    high = stages.max(axis=1)
    unique = stages.eq(high, axis=0).sum(axis=1) == 1

    def binary(pos, neg):
        return np.select([pos, neg], [1.0, 0.0], default=np.nan)

    post = (high > 0.5) & unique
    none = high < 0.5
    non = (m.major < 0.5) & (m.minor < 0.5)
    return pd.DataFrame(
        {
            "major_post": binary(post & (m.maj_post == high), none),
            "any_post": binary(
                post & ((m.maj_post == high) | (m.min_post == high)), none
            ),
            "major_all": binary((m.major > 0.5) & (m.major > m.minor), non),
            "any_all": binary((m.major > 0.5) | (m.minor > 0.5), non),
        }
    )


def strings(t, k):
    return np.char.strip(t[k].astype(str))


def one_to_one(sky, cat, limit):
    i, d, _ = sky.match_to_catalog_sky(cat)
    _, second, _ = sky.match_to_catalog_sky(cat, nthneighbor=2)
    ok = (d.arcsec <= limit) & (second.arcsec > limit)
    ok &= ~pd.Series(i).where(ok).duplicated(keep=False).values
    return i, d.arcsec, ok


def run():
    z = (
        pd.read_csv(ROOT / "results/history/real.csv")
        .query("quality")
        .merge(
            pd.read_csv(ROOT / "results/gradients/manga.csv"),
            on="plateifu",
            validate="1:1",
        )
    )
    assert len(z) == z.mangaid.nunique() == 158
    sky = SkyCoord(z.ra, z.dec, unit="deg")
    m = pd.read_fwf(
        DATA / "merger.txt",
        skiprows=85,
        header=None,
        names=list(cols),
        colspecs=[(l - 1, r) for l, r in cols.values()],
        dtype={"objid": str},
    )
    assert (
        len(m) == 7669
        and not m.isna().any().any()
        and (m[["sn", "outlier", "seg"]] == 0).all().all()
    )
    assert m.iloc[:, 9:].apply(lambda c: c.between(0, 1)).all().all()
    y = labels(m)
    assert y.any_all.sum() == 3969 and (y.any_all == 0).sum() == 3700
    i, d, ok = one_to_one(sky, SkyCoord(m.mra, m.mdec, unit="deg"), 1)
    ds = sky.separation(SkyCoord(m.sra.iloc[i], m.sdec.iloc[i], unit="deg")).arcsec
    ok &= (
        ~m.objid.iloc[i].reset_index(drop=True).where(ok).duplicated(keep=False).values
    )
    out = z[
        ["plateifu", "mangaid", "ra", "dec", "z", "logM", "density_contrast"]
    ].copy()
    out["sep_manga"] = d
    out["sep_sdss"] = np.where(ok, ds, np.nan)
    for k in ["seq", "objid", *list(cols)[9:]]:
        out[k] = m[k].iloc[i].reset_index(drop=True).where(ok)
    for k in y:
        out[k] = np.where(ok & (ds <= 2), y[k].values[i], np.nan)
        out[k + "_wide"] = np.where(ok & (ds <= 20), y[k].values[i], np.nan)
    t = fits.getdata(DATA / "manga_visual_morpho-2.0.1.fits", 1)
    vis = pd.DataFrame(
        {
            "plateifu": strings(t, "plateifu"),
            "mangaid": strings(t, "MANGAID"),
            "tidal": t["Tidal"].astype(int),
        }
    )
    out = out.merge(vis, on=["plateifu", "mangaid"], validate="1:1")
    assert len(out) == 158
    for k, file in [
        ("GZ2", "MaNGA_gz-v2_0_1.fits"),
        ("GZD", "MaNGA_GZD_auto-v1_0_1.fits"),
    ]:
        t = fits.getdata(DATA / file, 1)
        if k == "GZD":
            v = t["merging_merger_fraction"].astype(float)
        else:
            a = t["t06_odd_a14_yes_weighted_fraction"].astype(float)
            b = t["t08_odd_feature_a24_merger_weighted_fraction"].astype(float)
            v = np.where(a == 0, 0, np.where((a > 0) & (b >= 0), a * b, np.nan))
        q = pd.DataFrame({"plateifu": strings(t, "PLATEIFU"), k: v})
        q = q[q.plateifu.isin(out.plateifu) & q[k].between(0, 1)]
        out = out.merge(q, on="plateifu", how="left", validate="1:1")
    u = pd.read_csv(DATA / "mummi.csv")
    j, _sep, keep = one_to_one(
        SkyCoord(out.ra, out.dec, unit="deg"), SkyCoord(u.ra, u.decl, unit="deg"), 2
    )
    out["votes"] = np.where(keep, u.SG1_votes.values[j], np.nan)
    out["mummi_class"] = np.where(keep, u.merger_class.values[j], np.nan)
    out.to_csv(OUT / "labels.csv", index=False)
    print(ok.sum(), sum(ok & (ds <= 2)), out[["GZ2", "GZD", "votes"]].count())
    print(
        out[["major_post", "any_post", "major_all", "any_all", "tidal"]].agg(
            ["count", "sum"]
        )
    )
    (OUT / "sources.json").write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(DATA.iterdir())
                if not p.name.startswith(".")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
