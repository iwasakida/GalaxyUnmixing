import json
import time
from concurrent.futures import ThreadPoolExecutor

from source import ROOT, get

DEV = ROOT / "data/dev"
IDS = json.loads((ROOT / "splits/config.json").read_text())["development"]
OUT = ROOT / "results/dev"

if __name__ == "__main__":
    jobs = []
    for sid in IDS:
        for name, url in [
            ("tree.h5", "sublink_gal/full.hdf5"),
            (
                "stars.h5",
                "cutout.hdf5?stars=ParticleIDs,Coordinates,Masses,GFM_StellarFormationTime,GFM_Metallicity,Velocities",
            ),
            ("info.json", ""),
        ]:
            jobs.append((f"99/subhalos/{sid}/" + url, DEV / "raw" / f"{sid}_{name}"))
    start = time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        for (_, path), task in zip(jobs, [pool.submit(get, *j) for j in jobs]):
            print(
                path.name,
                type(task.exception()).__name__ if task.exception() else "ok",
                round(time.monotonic() - start, 2),
                flush=True,
            )
