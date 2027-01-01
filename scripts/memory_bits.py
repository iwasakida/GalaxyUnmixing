"""Conditional origin information in projected maps with a finite-particle null."""

import itertools

import h5py
import numpy as np
from memory_events import DATA, OUT, ROOT, read, save
from scipy.special import xlogy

FIELDS = ["density", "age", "Z", "v", "sigma"]
VIEWS = ["xy", "yz", "zx"]
N = 32


def js(counts):
    prob = counts / counts.sum(axis=-1, keepdims=True)
    mean = prob.mean(axis=-2, keepdims=True)
    return (xlogy(prob, prob) - xlogy(prob, mean)).sum(axis=-1).mean(axis=-1) / np.log(
        2
    )


def conditional(counts):
    return js(counts) - js(counts.reshape(*counts.shape[:-1], 8, 4).sum(-1))


def bins_for(image):
    yy, xx = np.indices((64, 64)) - 31.5
    radius = np.minimum((np.hypot(xx, yy) / 4).astype(int), 7).ravel()
    values = image.reshape(5, -1)
    codes = np.zeros_like(values, dtype=int)
    for band in range(8):
        pixels = np.flatnonzero((radius == band) & (values[0] > 0))
        if not len(pixels):
            continue
        for k, line in enumerate(values):
            order = pixels[np.argsort(line[pixels])]
            w = np.cumsum(values[0, order])
            cut = line[order[np.searchsorted(w, w[-1] * np.array([0.25, 0.5, 0.75]))]]
            codes[k, pixels] = band * 4 + np.searchsorted(cut, line[pixels])
    return radius, codes


def measure(image, index, mass, is_donor, rng):
    radius, codes = bins_for(image)
    order = np.argsort(radius[index], kind="stable")
    ix = index[order]
    m = mass[order]
    target = is_donor[order]
    borders = np.searchsorted(radius[ix], np.arange(9))
    w = np.zeros((N + 1, 4096))
    w[0] = np.bincount(ix[target], m[target], minlength=4096)
    for a, b in itertools.pairwise(borders):
        n = target[a:b].sum()
        if not n:
            continue
        for j in range(1, N + 1):
            subset = rng.choice(b - a, int(n), replace=False) + a
            w[j] += np.bincount(ix[subset], m[subset], minlength=4096)
    total = np.bincount(ix, m, minlength=4096)
    weights = np.stack([np.maximum(total - w, 0), w], axis=1)
    counts = np.empty((5, N + 1, 2, 32))
    for k, code in enumerate(codes):
        counts[k] = np.array(
            [
                np.bincount(code, weight, minlength=32)
                for weight in weights.reshape(-1, 4096)
            ]
        ).reshape(N + 1, 2, 32)
    info = conditional(counts)
    assert np.all((info >= -1e-10) & (info <= 1 + 1e-10))
    radial = js(counts[0, 0].reshape(2, 8, 4).sum(-1))
    return info, radial, counts


def process(i, events):
    folder = ROOT / f"data/{events[0]['source']}/derived"
    with (
        h5py.File(folder / f"stars_{i}.h5") as s,
        h5py.File(folder / f"origins_{i}.h5") as o,
        h5py.File(folder / f"maps_{i}.h5") as f,
    ):
        assert np.array_equal(s["particle_id"][:], o["particle_id"][:])
        use = s["inside_3rhalf"][:]
        pix = (
            np.floor((s["xyz_kpc"][:][use] / f.attrs["radius_kpc"] + 1) * 32)
            .astype(int)
            .clip(0, 63)
        )
        mass = s["mass_msun"][:][use]
        donors = o["donor_id"][:][use]
        main = (donors == -1) & (o["host_node"][:][use] != -1)
        for e in events:
            source = donors == int(e["donor"])
            keep = main | source
            assert np.isclose(
                mass[source].sum() / mass[donors != -1].sum(), float(e["q"])
            )
            stats = []
            for v, plane in enumerate(VIEWS):
                image = f[plane + "/input"][:]
                ix = pix[:, v] + 64 * pix[:, (v + 1) % 3]
                assert np.allclose(
                    np.bincount(ix, mass, minlength=4096),
                    image[0].ravel() * (f.attrs["radius_kpc"] / 32) ** 2,
                )
                rng = np.random.default_rng([46, i, int(e["rank"]), v])
                stats.append(measure(image, ix[keep], mass[keep], source[keep], rng))
            info = np.mean([s[0] for s in stats], axis=0)
            result = {
                **e,
                "n_donor": int(source.sum()),
                "n_main": int(main.sum()),
                "radius_bits": np.mean([s[1] for s in stats]),
            }
            for k, name in enumerate(FIELDS):
                result[name + "_raw"] = info[k, 0]
                result[name + "_null"] = info[k, 1:].mean()
                result[name] = info[k, 0] - info[k, 1:].mean()
            yield result, np.stack([s[2] for s in stats])


if __name__ == "__main__":
    rows = read(OUT / "events.csv")
    records = []
    with h5py.File(DATA / "origin_bins.h5", "w") as f:
        arr = f.create_dataset(
            "counts",
            shape=(len(rows), 3, 5, N + 1, 2, 32),
            dtype="f8",
            chunks=(1, 3, 5, N + 1, 2, 32),
            compression="gzip",
            shuffle=True,
        )
        arr.attrs["axes"] = (
            "events.csv row, xy/yz/zx, density/age/Z/v/sigma, observed+32 permutations, main/donor, radius*4+quartile"
        )
        for j, i in enumerate(dict.fromkeys(r["sid"] for r in rows)):
            for rec, c in process(int(i), [r for r in rows if r["sid"] == i]):
                arr[len(records)] = c
                records.append(rec)
            if j % 20 == 0:
                print(j, len(records), flush=True)
    assert [r["donor"] for r in rows] == [r["donor"] for r in records]
    save(OUT / "bits.csv", records)
