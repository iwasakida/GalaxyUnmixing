"""Forward-model the MaNGA spatial response for split-particle origin information."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from dyn_radial import EDGES, ROOT, TRACK, N, js, read, save, snapshot
from scipy.special import ndtr

DATA = ROOT / "data/observing"
OUT = ROOT / "results/observing"
BASE = ROOT / "results/dynamics"
TIMES = (0, 1, 2, 4)
REPS = 3
STEP = 0.5 * 1.8 / 2.54
FLOOR = np.array([0.05, 0.15, 0.10, 10.0, 15.0])
CASES = ["psf", "bin", "mock", "double", "noise", "rotate"]


def transfer(n, center, width, sigma):
    edges = np.arange(n + 1) - center - 0.5
    src = (np.arange(64) - 31.5) * width
    return np.diff(ndtr((edges[:, None] - src) / sigma), axis=0)


def maps(raw, seg, errors, noise):
    # Surface mass remains spaxel-resolved. Other fields share a spectral fit.
    def recover(x):
        m = np.maximum(x[0], 1e-25)
        age, z, v, v2 = x[1:] / m
        return np.array(
            [
                np.log10(m),
                np.log10(age.clip(1e-8)),
                np.log10(z.clip(1e-10)),
                v,
                np.sqrt((v2 - v * v).clip(0)),
            ]
        )

    fine = recover(raw)
    grouped = recover(np.array([np.bincount(seg, w) for w in raw]))[:, seg]
    grouped[0] = fine[0]
    delta = errors * noise[:, seg]
    return np.stack([fine, grouped, grouped + delta, grouped + 2 * delta, delta])


def histogram(values, band, m, index, mass, side, rng):
    # Pixel weights for both origins, including the within-band null.
    total = np.bincount(index, mass, minlength=len(m))
    donor = np.zeros((N + 1, len(m)))
    donor[0] = np.bincount(index[side], mass[side], minlength=len(m))
    hist = np.zeros((len(values), 2, N + 1, 8, 4))
    for b in range(8):
        ids = np.flatnonzero(band[index] == b)
        n = side[ids].sum()
        if not len(ids):
            continue
        if n:
            for j in range(1, N + 1):
                sub = rng.choice(ids, n, replace=False)
                donor[j] += np.bincount(index[sub], mass[sub], minlength=len(m))
        px = np.flatnonzero(band == b)
        line = values[:, px]
        order = np.argsort(line, axis=1)
        cum = m[px[order]].cumsum(1)
        cuts = np.stack(
            [np.argmax(cum >= cum[:, [-1]] * q, 1) for q in [0.25, 0.5, 0.75]], 1
        )
        limits = np.take_along_axis(line, np.take_along_axis(order, cuts, 1), 1)
        code = (line[:, :, None] > limits[:, None, :]).sum(2)
        bins = (
            (code[:, :, None] == np.arange(4))
            .transpose(1, 0, 2)
            .reshape(len(px), -1)
            .astype(float)
        )
        w = donor[:, px]
        weights = np.stack([(total[px] - w).clip(0), w])
        hist[:, :, :, b] = (
            (weights @ bins).reshape(2, N + 1, -1, 4).transpose(2, 0, 1, 3)
        )
    return hist.reshape(-1, 2, N + 1, 4, 8).transpose(3, 0, 2, 1, 4)


def observe(frame, cohort, split, template, v, seed):
    ids, s, radius = frame
    rng = np.random.default_rng(seed)
    first = np.isin(ids, split)
    main, side = [np.isin(ids, g) for g in cohort]
    assert main.sum() == len(cohort[0]) and side.sum() == len(cohort[1])
    mass = s["mass_msun"]
    vel = s["velocity_kms"][:, (v + 2) % 3]
    coords = s["xyz_kpc"][:, [v, (v + 1) % 3]]
    pix = np.floor((coords / radius + 1) * 32).astype(int).clip(0, 63)
    imgindex = pix[:, 0] + 64 * pix[:, 1]
    t = template
    a = t["ssp"]
    h, w = a.shape[1:]
    cx, cy = float(t["cx"]), float(t["cy"])
    sig = float(t["psf"]) / 2.35482 / 0.5
    width = radius / 32 / STEP
    tx, ty = [transfer(n, c, width, sig) for n, c in [(w, cx), (h, cy)]]
    yy, xx = np.indices((h, w))
    r = np.hypot(xx - cx, yy - cy) * STEP * 3 / radius
    ok = (
        (a[1] > 0)
        & (a[19] > 0)
        & (a[6] > 0)
        & (r < 3)
        & np.isfinite(a[[20, 7, 10, 14, 16]]).all(0)
    )
    ok &= (a[7] <= 1) & (a[14] <= 100) & (a[16] <= 100)
    band = np.searchsorted(EDGES, r[ok], side="right") - 1
    seg = a[1][ok].astype(int)
    err = np.maximum(FLOOR[:, None], a[[20, 7, 10, 14, 16]][:, ok])
    noise = rng.normal(size=(5, seg.max() + 1))
    # One independent, mass-weighted packet per held-out star.
    xy = np.rint(
        (pix - 31.5) * width + rng.normal(0, sig, pix.shape) + [cx, cy]
    ).astype(int)
    x, y = xy.T
    grid = np.full((h, w), -1)
    grid[ok] = np.arange(ok.sum())
    idx = grid[y.clip(0, h - 1), x.clip(0, w - 1)]
    visible = (x >= 0) & (y >= 0) & (x < w) & (y < h) & (idx >= 0) & (main | side)
    count = np.array(
        [np.bincount(band[idx[visible & g]] // 2, minlength=4) for g in (main, side)]
    ).T
    hist = 0
    for build in [first, ~first]:

        def field(q, build=build):
            src = np.bincount(
                imgindex[build], (mass * q)[build], minlength=4096
            ).reshape(64, 64)
            return np.stack([(ty @ img @ tx.T)[ok] for img in (src, np.rot90(src))])

        raw = np.array(
            [field(q) for q in [1, s["age_gyr"], s["metallicity"], vel, vel**2]]
        )
        raw, rotated = raw.transpose(1, 0, 2)
        values = np.concatenate(
            [maps(raw, seg, err, noise), maps(rotated, seg, err, noise)[2:3]]
        )
        use = visible & ~build
        hist += histogram(
            values.reshape(30, -1), band, raw[0], idx[use], mass[use], side[use], rng
        )
    z = np.full((4, 30, 2), np.nan)
    for b in np.flatnonzero(count.min(1) >= 20):
        q = hist[b]
        info = js(q) - js(q.reshape(30, N + 1, 2, 2, 4).sum(-1))
        assert np.isfinite(info).all() and info.min() > -1e-9
        z[b, :, 0] = info[:, 0]
        z[b, :, 1] = info[:, 1:].mean(1)
    return z.reshape(4, 6, 5, 2), count


def event(rows):
    r = rows[0]
    with h5py.File(ROOT / f"data/{r['source']}/raw/{r['sid']}_tree.h5") as tree:
        frames = [snapshot(s, tree) for s in rows]
    with h5py.File(ROOT / f"data/track/events/{r['donor']}.h5") as f:
        cohort = [f[k][:] for k in ["main", "side"]]
    sid = int(r["sid"])
    unique = np.unique(np.concatenate([x[0] for x in frames]))
    split = unique[np.random.default_rng([46, sid]).random(len(unique)) < 0.5]
    choices = np.random.default_rng([467, sid]).choice(15, REPS, replace=False)
    names = read(OUT / "templates.csv")
    templates = [
        dict(np.load(DATA / f"raw/{names[j]['template']}.npz")) for j in choices
    ]
    scores = []
    counts = []
    for row, frame in zip(rows, frames):
        if float(row["target"]) not in TIMES:
            continue
        res = [
            observe(
                frame,
                cohort,
                split,
                t,
                v,
                [467, sid, int(row["rank"]), int(row["snap"]), v, j],
            )
            for j, t in enumerate(templates)
            for v in range(3)
        ]
        a, b = zip(*res)
        scores.append(a)
        counts.append(b)
    return np.array(scores), np.array(counts), choices


if __name__ == "__main__":
    lookup = {(r["donor"], float(r["target"])): r for r in read(TRACK / "epochs.csv")}
    groups = {}
    index = []
    for i, r in enumerate(read(BASE / "epochs.csv")):
        t = float(r["target"])
        groups.setdefault(r["donor"], []).append(lookup[r["donor"], t])
        if t in TIMES:
            index.append(
                {
                    "row": i,
                    "sid": r["sid"],
                    "donor": r["donor"],
                    "target": t,
                    "group": r["group"],
                    "radius": r["radius"],
                }
            )
    assert [r["donor"] for r in index] == [d for d in groups for t in TIMES]
    assert [r["target"] for r in index] == list(TIMES) * len(groups)
    save(OUT / "index.csv", index)
    with ProcessPoolExecutor(5) as pool:
        rows = []
        for j, result in enumerate(pool.map(event, groups.values())):
            rows.append(result)
            if j % 10 == 0:
                print(j, flush=True)
    s, n, c = map(np.array, zip(*rows))
    np.savez_compressed(
        DATA / "scores.npz", scores=s.astype("f4"), counts=n, templates=c
    )
