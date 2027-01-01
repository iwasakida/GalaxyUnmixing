"""Retain aperture means from DR17 FLUX prefixes, without persisting cubes."""

import hashlib
import io
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from common_fetch import ROOT, address
from reversal_data import scale

DATA = ROOT / "data/refit"
OUT = ROOT / "results/refit"


def plan():
    t = pd.read_csv(ROOT / "data/reversal/scale.csv").merge(
        pd.read_csv(ROOT / "data/reversal/main.csv")[
            ["plateifu", "z", "logM", "ba", "mangaid"]
        ],
        on="plateifu",
        validate="1:1",
    )
    assert len(t) == t.mangaid.nunique() == 377
    return t.sample(frac=1, random_state=2501)


def fetch(r):
    pid = r.plateifu
    path = DATA / f"{pid}.npz"
    if path.exists():
        return
    for attempt in range(3):
        try:
            de = zlib.decompressobj(31)
            buf = bytearray()
            digest = hashlib.sha256()
            size = 0
            need = None
            with requests.get(
                address(pid),
                headers={
                    "Range": f"bytes=0-{ {19: 7, 37: 11, 61: 16, 91: 22, 127: 29}[int(pid.split('-')[1][:-2])] * 1048576 - 1 if attempt == 0 else 41943039 }"
                },
                stream=True,
                timeout=(15, 50),
            ) as response:
                response.raise_for_status()
                assert response.status_code == 206 and response.headers[
                    "Content-Range"
                ].startswith("bytes 0-")
                for chunk in response.iter_content(262144):
                    size += len(chunk)
                    digest.update(chunk)
                    buf.extend(de.decompress(chunk))
                    if need is None and len(buf) > 180000:
                        stream = io.BytesIO(buf)
                        h = fits.Header.fromfile(stream)
                        x = fits.Header.fromfile(stream)
                        offset = stream.tell()
                        assert (
                            h["PLATEIFU"] == pid
                            and h["VERSDRP3"] == "v3_1_1"
                            and not h["DRP3QUAL"] & (1 << 30)
                        )
                        assert (
                            x["EXTNAME"] == "FLUX"
                            and x["BITPIX"] == -32
                            and x["CTYPE3"] == "WAVE-LOG"
                            and abs(x["CRVAL3"] - 3621.595985) < 0.001
                            and abs(x["CD3_3"] - 0.8339033) < 1e-5
                        )
                        n = (
                            int(
                                np.ceil(
                                    np.log10(5100 * (1 + r.z) / x["CRVAL3"]) * 10000
                                )
                            )
                            + 2
                        )
                        ny, nx = x["NAXIS2"], x["NAXIS1"]
                        need = offset + 4 * n * ny * nx
                    if need and len(buf) >= need:
                        break
            assert len(buf) >= need
            cube = np.frombuffer(
                buf, dtype=">f4", offset=offset, count=n * nx * ny
            ).reshape(n, ny, nx)
            y, j = np.indices((ny, nx))
            rad = np.hypot(j + 1 - x["CRPIX1"], y + 1 - x["CRPIX2"]) * 0.5 * scale(r.z)
            wave = x["CRVAL3"] * 10 ** (np.arange(n) * 0.0001)
            flux = []
            cov = []
            for k in (0, 1):
                block = cube[:, (rad >= 2 * k) & (rad < 2 * k + 2)].astype(float)
                ok = np.isfinite(block) & (block != 0)
                cov.append(ok.mean(1))
                flux.append(np.where(ok, block, 0).sum(1) / ok.sum(1).clip(1))
            np.savez_compressed(
                path,
                wave=wave,
                flux=flux,
                coverage=cov,
                sha256=digest.hexdigest(),
                nbytes=size,
                url=address(pid),
            )
            print(pid, size, flush=True)
            return
        except (
            OSError,
            ValueError,
            AssertionError,
            zlib.error,
            requests.RequestException,
        ) as e:
            print(pid, repr(e)[:140], flush=True)
            time.sleep(2**attempt)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(9) as pool:
        list(pool.map(fetch, plan().itertuples()))
