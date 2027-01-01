import json
import os
import threading
from pathlib import Path

import h5py
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BASE = "https://www.tng-project.org/api/TNG100-1/snapshots/"
local = threading.local()


def api_key():
    if os.environ.get("TNG_API_KEY"):
        return os.environ["TNG_API_KEY"]
    key = next(
        line.split("=", 1)[1].strip().strip('"').strip("'")
        for line in (ROOT.parent / "GalaxyMergerMemory/.env.tng")
        .read_text()
        .splitlines()
        if "TNG_API_KEY=" in line
    )
    return key


def get(url, path):
    if path.exists():
        return
    if not hasattr(local, "session"):
        session = requests.Session()
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=1,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        local.session = session
    key = api_key()
    r = local.session.get(
        BASE + url, headers={"api-key": key}, timeout=90, allow_redirects=False
    )
    if r.is_redirect:
        r = local.session.get(r.headers["Location"], timeout=120)
    if r.status_code != 200:
        raise ValueError((path.name, r.status_code))
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    if path.suffix == ".h5":
        with h5py.File(tmp) as f:
            assert len(f)
    else:
        json.loads(r.content)
    tmp.replace(path)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    jobs = []
    for sid in [542816, 214458]:
        prefix = f"99/subhalos/{sid}/"
        for name, url in [
            ("tree.h5", "sublink_gal/full.hdf5"),
            (
                "stars.h5",
                "cutout.hdf5?stars=ParticleIDs,Coordinates,Masses,GFM_StellarFormationTime,GFM_Metallicity,Velocities",
            ),
            ("info.json", ""),
        ]:
            jobs.append((prefix + url, RAW / f"{sid}_{name}"))
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(get, *job) for job in jobs]
        for (_, path), task in zip(jobs, tasks):
            if task.exception():
                raise RuntimeError(
                    f"{path.name}: {type(task.exception()).__name__}"
                ) from None
            print(path.name, "OK")
