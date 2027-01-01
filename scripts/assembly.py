"""Read only the catalog cells needed for the two pilot galaxies."""

import io
import json

import h5py
import requests
from source import BASE, RAW, api_key


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.cache = {}
        self.session = requests.Session()
        self.size = 28146337664
        self.transferred = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = [0, self.position, self.size][whence] + offset
        return self.position

    def readinto(self, buffer):
        cursor = 0
        while cursor < len(buffer) and self.position < self.size:
            block = self.position // 65536 * 65536
            if block not in self.cache:
                last = min(block + 65536, self.size) - 1
                with self.session.get(
                    self.url,
                    headers={"Range": f"bytes={block}-{last}"},
                    stream=True,
                    timeout=45,
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers["Content-Range"]
                        != f"bytes {block}-{last}/{self.size}"
                    ):
                        raise OSError("catalog size or range mismatch")
                    self.cache[block] = r.content
                    self.transferred += len(r.content)
            start = self.position - block
            data = self.cache[block][start : start + len(buffer) - cursor]
            if not data:
                raise OSError("incomplete block")
            buffer[cursor : cursor + len(data)] = data
            self.position += len(data)
            cursor += len(data)
        return cursor


def extract(
    ids, target, fields=("StellarMassFromCompletedMergers", "StellarMassTotal")
):
    key = api_key()
    api = BASE.split("snapshots/")[0] + "files/stellar_assembly.hdf5"
    response = requests.get(
        api, headers={"api-key": key}, allow_redirects=False, timeout=30
    )
    reader = RangeReader(response.headers["Location"])
    output = {"source": api, "size": reader.size, "snapshot": 99}
    with h5py.File(reader, "r") as f:
        group = f["Snapshot_99"]
        for sid in ids:
            output[str(sid)] = {
                name: float(group[name][sid])
                for name in group
                if (len(ids) == 2 and name.startswith("StellarMass")) or name in fields
            }
            print(sid, reader.transferred, flush=True)
    output["bytes_read"] = reader.transferred
    target.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    import sys

    if "--dev" in sys.argv:
        from dev import DEV, IDS

        if "--audit" in sys.argv:
            extract(IDS, DEV / "raw/in_situ.json", ("StellarMassInSitu",))
        else:
            extract(IDS, DEV / "raw/assembly.json")
    else:
        extract([542816, 214458], RAW / "assembly.json")
