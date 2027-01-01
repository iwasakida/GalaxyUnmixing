"""Retain the measured FLUX samples inside the two apertures, with pixel coordinates."""

import hashlib
import io
import zlib
from pathlib import Path

import numpy as np
from astropy.io import fits
from common_fetch import SAVE, geometry, plan


def retain(r):
    pid = r["plateifu"]
    dest = SAVE / "spaxels" / (pid + ".npz")
    if dest.exists() or not (SAVE / (pid + ".npz")).exists():
        return
    with np.load(SAVE / (pid + ".npz")) as obs:
        if obs["wave"][-1] / (1 + r["z"]) < 5100:
            return
        buf = (Path("/tmp/cube17") / (pid + ".slice")).read_bytes()[
            : int(obs["nbytes"])
        ]
        assert hashlib.sha256(buf).hexdigest() == obs["sha256"].item()
        raw = zlib.decompressobj(31).decompress(buf)
        stream = io.BytesIO(raw)
        fits.Header.fromfile(stream)
        header = fits.Header.fromfile(stream)
        assert header["PLATEIFU"] == pid and header["EXTNAME"] == "FLUX"
        _, d, ok, _, _ = geometry(r)
        y, x = np.where(ok & (d < 4))
        n = len(obs["wave"])
        f = np.frombuffer(
            raw, dtype=">f4", count=n * d.size, offset=stream.tell()
        ).reshape(n, *d.shape)[:, y, x]
        ring = (d[y, x] >= 2).astype("i1")
        for k in [0, 1]:
            flux = f[:, ring == k].astype(float)
            use = np.isfinite(flux) & (flux != 0)
            recovered = np.where(use, flux, 0).sum(1) / use.sum(1).clip(1)
            np.testing.assert_allclose(
                recovered, obs["flux"][k], rtol=1e-10, atol=1e-10
            )
        np.savez_compressed(dest, flux=f, x=x, y=y, ring=ring, wave=obs["wave"])


if __name__ == "__main__":
    (SAVE / "spaxels").mkdir(exist_ok=True)
    for r in plan():
        retain(r)
