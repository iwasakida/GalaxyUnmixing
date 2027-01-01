"""Extract only the SSP extension from public DR17 cubes."""

import gzip
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from track_fetch import ROOT, save

DATA = ROOT / "data/observing"
OUT = ROOT / "results/observing"
URL = "https://data.sdss.org/sas/dr17/manga/spectro/pipe3d/v3_1_1/3.1.1"


def fetch(pair):
    plate, ifu = pair
    url = f"{URL}/{plate}/manga-{plate}-{ifu}.Pipe3D.cube.fits.gz"
    dest = DATA / f"raw/{plate}-{ifu}.npz"
    if not dest.exists():
        buf = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "75",
                "--retry",
                "2",
                "--range",
                "0-1048575",
                url,
            ]
        )
        with gzip.GzipFile(fileobj=io.BytesIO(buf)) as z:
            raw = z.read(1250000)
        with fits.open(io.BytesIO(raw)) as f:
            h = f[0].header
            assert (
                f[1].header["DESC_20"].strip().startswith("error in the stellar mass")
            )
            assert abs(h["CD2_2"] * 3600 - 0.5) < 0.001
            s = f[1].data.astype(float)
            assert np.isfinite(s[1]).all()
            np.savez_compressed(
                dest,
                ssp=s.astype("f4"),
                psf=h["RFWHM"],
                cx=h["CRPIX1"] - 1,
                cy=h["CRPIX2"] - 1,
            )
    d = np.load(dest)
    s = d["ssp"]
    ok = (s[1] > 0) & (s[19] > 0) & (s[6] > 0)
    return dict(
        template=dest.stem,
        url=url,
        psf=float(d["psf"]),
        pixels=int(ok.sum()),
        segments=len(np.unique(s[1][ok])),
        **{f"med_{i}": float(np.median(s[i][ok])) for i in [20, 7, 10, 14, 16]},
    )


if __name__ == "__main__":
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        save(
            OUT / "templates.csv",
            list(
                pool.map(
                    fetch,
                    [(p, i) for p in [8485, 7443, 7815] for i in range(12701, 12706)],
                )
            ),
        )
