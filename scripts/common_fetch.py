"""Read the blue FLUX prefix of each DR17 cube and retain only two aperture spectra."""

import hashlib
import io
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from grad_manga import OUT, ROOT, geometry

SAVE = ROOT / "data/common"
RES = ROOT / "results/common"
BASE = "https://data.sdss.org/sas/dr17/manga/spectro/redux/v3_1_1"


def plan():
    d = pd.read_csv(RES / "plan.csv")
    return (
        d.merge(
            pd.read_csv(OUT / "radial_catalog.csv"),
            on="plateifu",
            validate="one_to_one",
        )
        .merge(
            pd.read_csv(ROOT / "results/detection/galaxies.csv")[["sid", "source"]],
            on="sid",
            validate="one_to_one",
        )
        .to_dict("records")
    )


def address(pid):
    return f"{BASE}/{pid.split('-')[0]}/stack/manga-{pid}-LOGCUBE.fits.gz"


def extract(row, buf):
    pid = row["plateifu"]
    raw = zlib.decompressobj(31).decompress(buf)
    file = io.BytesIO(raw)
    h = fits.Header.fromfile(file)
    x = fits.Header.fromfile(file)
    assert (
        h["PLATEIFU"] == pid
        and h["VERSDRP3"] == "v3_1_1"
        and not h["DRP3QUAL"] & (1 << 30)
    )
    assert x["EXTNAME"] == "FLUX" and x["BITPIX"] == -32 and x["CTYPE3"] == "WAVE-LOG"
    a, d, ok, t, _ = geometry(row)
    assert d.shape == (x["NAXIS2"], x["NAXIS1"]) and np.allclose(
        [t["cx"], t["cy"]], [x["CRPIX1"] - 1, x["CRPIX2"] - 1]
    )
    n = min(x["NAXIS3"], (len(raw) - file.tell()) // (4 * d.size))
    wave = x["CRVAL3"] * 10 ** (np.arange(n) * 0.0001)
    assert abs(x["CRVAL3"] - 3621.595985) < 0.001 and abs(x["CD3_3"] - 0.8339033) < 1e-5
    if wave[-1] / (1 + row["z"]) < 5100:
        raise ValueError("short")
    cube = np.frombuffer(
        raw, dtype=">f4", count=n * d.size, offset=file.tell()
    ).reshape(n, *d.shape)
    stack = []
    coverage = []
    pipe = []
    counts = []
    for ring in [ok & (d < 2), ok & (d >= 2) & (d < 4)]:
        y = cube[:, ring].astype(float)
        good = np.isfinite(y) & (y != 0)
        coverage.append(good.mean(1))
        stack.append(np.where(good, y, 0).sum(1) / good.sum(1).clip(1))
        counts.append(int(ring.sum()))
        pipe.append(
            [
                a[6, ring].mean() - 9,
                np.average(a[6, ring], weights=10.0 ** a[19, ring]) - 9,
                a[5, ring].mean() - 9,
                a[11, ring].mean(),
            ]
        )
    np.savez_compressed(
        SAVE / f"{pid}.npz",
        wave=wave,
        flux=stack,
        coverage=coverage,
        counts=counts,
        pipe=pipe,
        ebv=h["EBVGAL"],
        quality=h["DRP3QUAL"],
        url=address(pid),
        nbytes=len(buf),
        sha256=hashlib.sha256(buf).hexdigest(),
    )


_local = threading.local()


def get(row):
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    pid = row["plateifu"]
    if (SAVE / f"{pid}.npz").exists() and np.load(SAVE / f"{pid}.npz")["wave"][-1] / (
        1 + row["z"]
    ) > 5100:
        return
    try:
        p = Path("/tmp/cube17") / (pid + ".slice")
        buf = p.read_bytes() if p.exists() else b""
        if len(buf) > 12000000:
            try:
                extract(row, buf)
                print(pid, "cache", flush=True)
                return
            except ValueError:
                pass
        size = 24 * 1024**2
        if len(buf) >= size:
            size = 32 * 1024**2
        while len(buf) < size:
            with _local.session.get(
                address(pid),
                headers={"Range": f"bytes={len(buf)}-{size - 1}"},
                stream=True,
                timeout=(20, 45),
            ) as r:
                assert r.status_code == 206 and r.headers["Content-Range"].startswith(
                    f"bytes {len(buf)}-{size - 1}/"
                )
                with p.open("ab") as f:
                    for chunk in r.iter_content(131072):
                        f.write(chunk)
            buf = p.read_bytes()
        extract(row, buf)
        print(pid, "done", flush=True)
    except (
        requests.RequestException,
        OSError,
        ValueError,
        AssertionError,
        zlib.error,
    ) as e:
        print(pid, type(e).__name__, str(e)[:120], flush=True)


if __name__ == "__main__":
    Path("/tmp/cube17").mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(get, plan()[int(sys.argv[1]) : int(sys.argv[2])]))
