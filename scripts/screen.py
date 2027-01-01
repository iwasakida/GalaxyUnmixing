"""Download an aggregate-only catalog for all non-development candidates."""

import csv
import json

import h5py
import numpy as np
from assembly import BASE, RangeReader, api_key, requests
from source import ROOT

HOME_COUNT = ROOT / "data/count"
OUT = ROOT / "results/count"
CANDIDATES = [
    r
    for r in csv.DictReader((ROOT / "splits/galaxies.csv").open())
    if r["split_or_exclusion"] in ("train", "validation", "test")
]
FIELDS = [
    "StellarMassTotal",
    "StellarMassInSitu",
    "StellarMassFromCompletedMergers",
    "StellarMassFromCompletedMergersMajor",
    "StellarMassFromCompletedMergersMajorMinor",
]
if __name__ == "__main__":
    url = BASE.split("snapshots/")[0] + "files/stellar_assembly.hdf5"

    def connect():
        return requests.get(
            url, headers={"api-key": api_key()}, allow_redirects=False, timeout=30
        ).headers["Location"]

    reader = RangeReader(connect())
    idx = np.array([int(r["sid"]) for r in CANDIDATES])
    output = {str(i): {} for i in idx}
    for name in FIELDS:
        for retry in range(6):
            try:
                with h5py.File(reader, "r") as f:
                    ds = f["Snapshot_99"][name]
                    for lo in range(0, len(idx), 64):
                        indices = idx[lo : lo + 64]
                        values = ds[indices]
                        for i, value in zip(indices, values):
                            output[str(i)][name] = float(value)
                print(name, reader.transferred, flush=True)
                break
            except (OSError, ValueError):
                reader.url = connect()
                reader.seek(0)
        else:
            raise RuntimeError(name)
    (HOME_COUNT / "raw/catalog.json").write_text(json.dumps(output))
