"""Check pair completeness, numerical identities, wavelength coverage and data provenance."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from common_fetch import RES, SAVE, plan
from common_fit import W
from ppxf.ppxf_util import vac_to_air


def verify():
    planned = pd.DataFrame(plan())
    d = pd.read_csv(RES / "pairs.csv")
    src = pd.read_csv(RES / "sources.csv")
    assert len(planned) == len(d) == len(src) == 162
    assert np.array_equal(d.sid, planned.sid) and np.array_equal(
        d.plateifu, src.plateifu
    )
    assert d.sid.is_unique and d.plateifu.is_unique and d.min_status.min() > 0
    dust = pd.read_csv(RES / "dust_pairs.csv")
    young = pd.read_csv(RES / "young_pairs.csv")
    for f in [dust, young]:
        assert np.array_equal(f.plateifu, d.plateifu)
    for k in ("age", "light", "dn", "Z"):
        np.testing.assert_allclose(
            d["gap_8p6_" + k] + dust["shift6_" + k], dust["gap6_" + k], atol=1e-7
        )
    for k, what in [("mass", "age"), ("light", "light")]:
        for threshold in ["1", "3"]:
            col = k + "_lt" + threshold
            np.testing.assert_allclose(
                young["gap_" + col] + young["remaining_" + col],
                d["gap_8p6_" + what],
                atol=1e-7,
            )
    summary = pd.read_csv(RES / "summary.csv").query("subset=='all'")
    np.testing.assert_allclose(
        summary.value, d[summary.field].mean().to_numpy(dtype=float), atol=1e-7
    )
    checked = 0
    for i, r in enumerate(src.itertuples()):
        with np.load(SAVE / (r.plateifu + ".npz")) as f:
            wave = vac_to_air(f["wave"] / (1 + planned.z.iloc[i]))
            assert wave[0] < W[0] < W[-1] < wave[-1] and np.all(np.diff(wave) > 0)
            assert np.isfinite(f["flux"]).all() and f["flux"].shape == (2, len(wave))
            assert f["sha256"].item() == r.sha256 and f["nbytes"].item() == r.nbytes
            with np.load(SAVE / "spaxels" / (r.plateifu + ".npz")) as pix:
                np.testing.assert_array_equal(pix["wave"], f["wave"])
                xy = np.stack([pix["x"], pix["y"]], axis=1)
                assert len(np.unique(xy, axis=0)) == len(xy)
                flux = pix["flux"].astype(float)
                for k in [0, 1]:
                    sub = flux[:, pix["ring"] == k]
                    good = np.isfinite(sub) & (sub != 0)
                    assert sub.shape[1] == f["counts"][k]
                    np.testing.assert_allclose(
                        np.where(good, sub, 0).sum(1) / good.sum(1).clip(1),
                        f["flux"][k],
                    )
        p = Path("/tmp/cube17") / (r.plateifu + ".slice")
        if p.exists():
            assert hashlib.sha256(p.read_bytes()[: r.nbytes]).hexdigest() == r.sha256
            checked += 1
    print(
        "pairs",
        len(d),
        "source prefixes checked",
        checked,
        "raw bytes",
        src.nbytes.sum(),
    )


if __name__ == "__main__":
    verify()
