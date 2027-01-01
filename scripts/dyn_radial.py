"""Cross-particle information within four projected annuli along the same tracks."""

import itertools
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from memory_bits import FIELDS, VIEWS, js
from track_fetch import ROOT, read, save
from track_measure import project, snapshot

TRACK = ROOT / "results/track"
DATA = ROOT / "data/dynamics"
OUT = ROOT / "results/dynamics"
for p in (DATA, OUT):
    p.mkdir(parents=True, exist_ok=True)
EDGES = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3])
YY, XX = np.indices((64, 64)) - 31.5
BAND = np.clip(
    np.searchsorted(EDGES, np.hypot(XX, YY) * 3 / 32, side="right") - 1, 0, 7
).ravel()
N = 32


def codes(image):
    values = image.reshape(5, -1)
    result = np.zeros(values.shape, dtype=int)
    for b in range(8):
        px = np.flatnonzero((BAND == b) & (values[0] > 0))
        if not len(px):
            continue
        for k, line in enumerate(values):
            order = px[np.argsort(line[px])]
            w = np.cumsum(values[0, order])
            cuts = line[order[np.searchsorted(w, w[-1] * np.array([0.25, 0.5, 0.75]))]]
            result[k, px] = 4 * b + np.searchsorted(cuts, line[px])
    return result


def histogram(image, index, mass, side, rng):
    code = codes(image)
    ix = np.argsort(BAND[index], kind="stable")
    pixels = index[ix]
    m = mass[ix]
    target = side[ix]
    borders = np.searchsorted(BAND[pixels], np.arange(9))
    weights = np.zeros((N + 1, 4096))
    weights[0] = np.bincount(pixels[target], m[target], minlength=4096)
    for a, b in itertools.pairwise(borders):
        n = target[a:b].sum()
        if not n:
            continue
        for j in range(1, N + 1):
            sub = rng.choice(b - a, int(n), replace=False) + a
            weights[j] += np.bincount(pixels[sub], m[sub], minlength=4096)
    total = np.bincount(pixels, m, minlength=4096)
    weights = np.stack([np.maximum(total - weights, 0), weights], axis=1)
    hist = np.array(
        [
            [np.bincount(c, w, minlength=32) for w in weights.reshape(-1, 4096)]
            for c in code
        ]
    ).reshape(5, N + 1, 2, 4, 8)
    numbers = np.array(
        [np.bincount(BAND[index[side == k]] // 2, minlength=4) for k in (0, 1)]
    )
    return hist, numbers


def measure(r, frame, cohort, split_ids):
    ids, stars, radius = frame
    half = np.isin(ids, split_ids)
    main, side = [np.isin(ids, g) for g in cohort]
    assert main.sum() == len(cohort[0]) and side.sum() == len(cohort[1])
    pix = np.floor((stars["xyz_kpc"] / radius + 1) * 32).astype(int).clip(0, 63)
    values = np.full((3, 4, 5, N + 1), np.nan)
    counts = np.zeros((3, 4, 2), int)
    for v, plane in enumerate(VIEWS):
        ix = pix[:, v] + 64 * pix[:, (v + 1) % 3]
        hist = 0
        for swap, build in enumerate((half, ~half)):
            image, mask, _ = project(
                {k: z[build] for k, z in stars.items()},
                np.zeros(build.sum(), int),
                radius,
                plane,
            )
            use = (main | side) & ~build & mask.ravel()[ix]
            rng = np.random.default_rng(
                [461, int(r["sid"]), int(r["rank"]), int(r["snap"]), swap, v]
            )
            h, n = histogram(image, ix[use], stars["mass_msun"][use], side[use], rng)
            hist = hist + h
            counts[v] += n.T
        for a in range(4):
            if counts[v, a].min() < 20:
                continue
            obs = hist[:, :, :, a, :]
            info = js(obs) - js(obs.reshape(5, N + 1, 2, 2, 4).sum(-1))
            assert (
                np.isfinite(info).all() and info.min() > -1e-9 and info.max() < 1 + 1e-9
            )
            values[v, a] = info
    return values, counts


def event(rows):
    r = rows[0]
    with h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as tree:
        frames = [snapshot(s, tree) for s in rows]
    with h5py.File(ROOT / f"data/track/events/{r['donor']}.h5") as f:
        cohort = [f[k][:] for k in ["main", "side"]]
    unique = np.unique(np.concatenate([x[0] for x in frames]))
    split = unique[np.random.default_rng([46, int(r["sid"])]).random(len(unique)) < 0.5]
    return [measure(row, frame, cohort, split) for row, frame in zip(rows, frames)]


def summarize():
    rec = []
    with h5py.File(DATA / "annuli.h5") as f:
        counts = f["counts"][:]
        values = f["information"][:]
    for i, r in enumerate(read(OUT / "epochs.csv")):
        for j in range(4):
            for cut in [20, 50]:
                ok = counts[i, :, j, :].min(1) >= cut
                row = {
                    k: r[k]
                    for k in ["sid", "donor", "group", "target", "elapsed", "dyn", "mu"]
                }
                row.update(zone=j, cut=cut, views=int(ok.sum()))
                for k, name in enumerate(FIELDS):
                    z = values[i, ok, j, k]
                    row[name] = (
                        (z[:, 0] - z[:, 1:].mean(1)).mean() if ok.sum() >= 2 else np.nan
                    )
                rec.append(row)
    save(OUT / "radial.csv", rec)


if __name__ == "__main__":
    lookup = {(r["donor"], float(r["target"])): r for r in read(TRACK / "epochs.csv")}
    grouped = {}
    for r in read(OUT / "epochs.csv"):
        grouped.setdefault(r["donor"], []).append(
            lookup[r["donor"], float(r["target"])]
        )
    with h5py.File(DATA / "annuli.h5", "w") as f, ProcessPoolExecutor(4) as pool:
        size = sum(map(len, grouped.values()))
        scores = f.create_dataset(
            "information",
            shape=(size, 3, 4, 5, N + 1),
            dtype="f4",
            compression="gzip",
            shuffle=True,
        )
        scores.attrs["axes"] = (
            "epochs.csv row, xy/yz/zx, 4 projected zones, density/age/Z/v/sigma, observed then 32 shuffled"
        )
        counts = f.create_dataset("counts", shape=(size, 3, 4, 2), dtype="i4")
        counts.attrs["axes"] = "epochs.csv row, view, zone, main/side"
        start = 0
        for i, result in enumerate(pool.map(event, grouped.values())):
            z, n = zip(*result)
            scores[start : start + len(z)] = np.stack(z)
            counts[start : start + len(z)] = np.stack(n)
            start += len(z)
            if i % 10 == 0:
                print(i, start, flush=True)
        assert start == size
    summarize()
