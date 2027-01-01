"""Extract only the selected rows of the DR17 FIREFLY MILES spatial bin and SSP tables."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from activity_fetch import ROOT
from astropy.io import fits

DATA = ROOT / "data/history"
OUT = ROOT / "results/history"
URL = "https://data.sdss.org/sas/dr17/manga/spectro/firefly/v3_1_1/manga-firefly-v3_1_1-miles.fits"
ETAG = '"60af611a-1842ef100"'
local = threading.local()


def extract(job):
    i, pid = job
    dest = DATA / f"{pid}.npz"
    if dest.exists():
        return
    if not hasattr(local, "s"):
        local.s = requests.Session()
    meta = {}
    try:
        for name, start, cols in [("geo", 2880000, 5), ("ssp", 3506829120, 24)]:
            size = 2800 * cols * 4
            pos = start + i * size
            with local.s.get(
                URL,
                headers={"Range": f"bytes={pos}-{pos + size - 1}", "If-Match": ETAG},
                timeout=(18, 45),
            ) as resp:
                resp.raise_for_status()
                assert (
                    resp.status_code == 206
                    and resp.headers["Content-Range"]
                    == f"bytes {pos}-{pos + size - 1}/6512636160"
                    and resp.headers["ETag"] == ETAG
                )
                buf = resp.content
            assert len(buf) == size
            meta[name] = np.frombuffer(buf, dtype=">f4").reshape(2800, cols)
            meta[name + "_sha"] = hashlib.sha256(buf).hexdigest()
        np.savez_compressed(dest, **meta, index=i)
        print(pid, "ok", flush=True)
    except requests.RequestException as e:
        print(pid, str(e)[:90], flush=True)


if __name__ == "__main__":
    with fits.open(ROOT.parent / "MaNGA_GasStellarMetallicity/raw/miles.fits") as h:
        m = h[1].data
        index = {
            (a.strip(), b.strip()): i
            for i, (a, b) in enumerate(zip(m["PLATEIFU"], m["MANGAID"]))
        }
    jobs = [
        (index[(r.plateifu, r.mangaid)], r.plateifu)
        for r in pd.read_csv(ROOT / "results/activity/real.csv").itertuples()
    ]
    with ThreadPoolExecutor(5) as pool:
        for _ in range(3):
            list(pool.map(extract, jobs))
