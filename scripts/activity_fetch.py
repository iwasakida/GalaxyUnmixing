"""Save the independent DR17 DAP line maps needed by Step 18."""

import gzip
import hashlib
import io
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from astropy.io import fits
from common_fetch import ROOT, plan

DATA = ROOT / "data/activity"
OUT = ROOT / "results/activity"
BASE = "https://data.sdss.org/sas/dr17/manga/spectro/analysis/v3_1_1/3.1.0"
TYPE = "HYB10-MILESHC-MASTARSSP"
LINES = ["Ha-6564", "Hb-4862", "OIII-5008", "NII-6585"]
local = threading.local()


def extract(pid, blob, url):
    with fits.open(io.BytesIO(gzip.decompress(blob))) as f:
        h = f[0].header
        assert h["PLATEIFU"] == pid and h["VERSDAP"] == "3.1.0" and h["DAPTYPE"] == TYPE

        def plane(ext, line):
            g = f[ext]
            (j,) = [
                i
                for i in range(1, g.header["NAXIS3"] + 1)
                if g.header[f"C{i:02}"] == line
            ]
            return g.data[j - 1]

        a = f["EMLINE_GFLUX"].header
        assert a["BUNIT"].startswith("1E-17")
        result = {
            ext: np.stack([plane(ext, line) for line in LINES])
            for ext in ["EMLINE_GFLUX", "EMLINE_GFLUX_MASK", "EMLINE_GFLUX_IVAR"]
        }
        np.savez_compressed(
            DATA / f"{pid}.npz",
            **result,
            ew=plane("EMLINE_GEW", LINES[0]),
            ew_mask=plane("EMLINE_GEW_MASK", LINES[0]),
            cx=a["CRPIX1"] - 1,
            cy=a["CRPIX2"] - 1,
            dap=h["DAPQUAL"],
            drp=h["DRP3QUAL"],
            mangaid=h["MANGAID"],
            url=url,
            sha256=hashlib.sha256(blob).hexdigest(),
            nbytes=len(blob),
        )


def fetch(row):
    pid = row["plateifu"]
    if (DATA / f"{pid}.npz").exists():
        return
    if not hasattr(local, "s"):
        local.s = requests.Session()
    url = f"{BASE}/{TYPE}/{pid.replace('-', '/')}/manga-{pid}-MAPS-{TYPE}.fits.gz"
    try:
        r = local.s.get(url, timeout=(22, 100))
        r.raise_for_status()
        extract(pid, r.content, url)
        print(pid, "ok", flush=True)
    except (requests.RequestException, EOFError, OSError) as e:
        print(pid, type(e).__name__, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        for _ in range(4):
            list(pool.map(fetch, plan()))
