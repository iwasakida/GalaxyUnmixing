"""Frozen galaxy splits and map preprocessing for the ablation study."""

import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ablation"
DATA = ROOT / "data/ablation"
for p in (OUT, DATA):
    p.mkdir(parents=True, exist_ok=True)
SETS = {
    "base": (),
    "mask": (),
    "density": (0,),
    "age": (1,),
    "Z": (2,),
    "v": (3,),
    "sigma": (4,),
    "da": (0, 1),
    "daz": (0, 1, 2),
    "dazv": (0, 1, 2, 3),
    "all": tuple(range(5)),
}
SEEDS = (46, 47, 48)
VIEWS = ["xy", "yz", "zx"]


def save(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare():
    cfg = json.loads((ROOT / "results/curve/frozen.json").read_text())
    groups = [("count", cfg["old"]), ("curve", cfg["new"]), ("size", cfg["test"])]
    with (ROOT / "splits/galaxies.csv").open() as f:
        fof = {int(r["sid"]): int(r["fof"]) for r in csv.DictReader(f)}
    rows = []
    images = []
    hashes = set()
    for folder, ids in groups:
        for i in ids:
            r = json.loads((ROOT / f"results/{folder}/label_{i}.json").read_text())
            assert r["sid"] == i and r["decision"] in ("one", "two")
            with h5py.File(ROOT / f"data/{folder}/derived/maps_{i}.h5") as f:
                assert f.attrs["sid"] == i and np.isclose(
                    f.attrs["radius_kpc"], 3 * r["rhalf"]
                )
                a = np.stack([f[v + "/input"][:] for v in VIEWS])
                mask = np.stack([f[v + "/valid"][:] for v in VIEWS])
                assert np.array_equal(a[:, 0] > 0, mask) and np.isfinite(a).all()
                assert np.allclose(
                    a[:, 0].sum((1, 2)) * (3 * r["rhalf"] / 32) ** 2, r["M"], rtol=1e-9
                )
            for im in a:
                hashes.add(hashlib.sha256(im.tobytes()).digest())
            a[:, 0] = np.log1p(4096 * a[:, 0] / a[:, 0].sum((1, 2), keepdims=True))
            a[:, 2] = np.log10(a[:, 2].clip(1e-7))
            images.append(np.concatenate([a, mask[:, None]], axis=1).astype("f"))
            rows.append(
                {
                    "sid": i,
                    "fof": fof[i],
                    "test": int(folder == "size"),
                    "y": int(r["decision"] == "two"),
                    "logM": np.log10(r["M"]),
                    "logR": np.log10(r["rhalf"]),
                    "logD": np.log10(r["D"]),
                }
            )
    assert len(hashes) == 660 and len({r["fof"] for r in rows}) == 220
    y = np.array([r["y"] for r in rows])
    assert sum(y[:165]) == 58 and sum(y[165:]) == 13
    tr, val = train_test_split(
        np.arange(165), test_size=33, stratify=y[:165], random_state=46
    )
    for j, r in enumerate(rows):
        r["inner_validation"] = int(j in val)
    save("split.csv", rows)
    np.savez_compressed(
        DATA / "inputs.npz",
        maps=np.stack(images),
        meta=np.array([[r[k] for k in ("logM", "logR", "logD")] for r in rows]),
        y=y,
        train=tr,
        val=val,
    )


def scalars(meta, with_d, idx):
    x = meta[:, : 3 if with_d else 2]
    return ((x - x[idx].mean(0)) / x[idx].std(0)).astype("f")


def normalized(maps, idx):
    a = maps.copy()
    valid = a[idx, :, 5] > 0
    stats = []
    for k in range(5):
        values = a[idx, :, k][valid]
        mu, sd = values.mean(dtype=float), values.std(dtype=float)
        stats.append((float(mu), float(sd)))
        a[:, :, k] = ((a[:, :, k] - mu) / sd) * a[:, :, 5]
    return a.astype("f"), stats


if __name__ == "__main__":
    prepare()
