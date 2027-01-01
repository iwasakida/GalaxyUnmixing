"""Paired PSF and error grid. No origin labels enter the inference features."""

from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from obs_measure import (
    BASE,
    FLOOR,
    ROOT,
    STEP,
    TIMES,
    TRACK,
    N,
    histogram,
    js,
    maps,
    read,
    save,
    snapshot,
)
from obs_measure import DATA as OBS
from obs_measure import OUT as OLD
from scipy.special import ndtr

OUT = ROOT / "results/frontier"
DATA = ROOT / "data/frontier"
FWHM = np.array([0.9, 1.8, 2.7, 3.6, 5.4])
ERROR = np.array([0, 0.25, 0.5, 1, 2])


def kernel(n, c, sigma):
    edge = np.arange(n + 1) - c - 0.5
    src = (np.arange(192) - 95.5) / 2
    return np.diff(ndtr((edge[:, None] - src) / sigma), axis=0)


def features(image, x, y):
    r = np.hypot(x, y)
    angle = np.arctan2(y, x)
    mean = image.mean(-1)
    a = image - mean[..., None]
    inner = r < 2
    grad = image[..., inner].mean(-1) - image[..., ~inner].mean(-1)
    # Project onto harmonics after removing the mean in narrow radial rings.
    rings = (r / 0.5).astype(int)
    ind = (rings[:, None] == np.arange(8)).astype(float)
    delta = a - (a @ ind / ind.sum(0).clip(1)) @ ind.T
    h = []
    for k in [1, 2, 3]:
        h.append(
            np.hypot(delta @ np.cos(k * angle), delta @ np.sin(k * angle)) / len(r)
        )
    return np.stack([mean, grad, a.std(-1), delta.std(-1), *h], -1)


def measure(frame, cohort, split, t, v, seed):
    ids, s, r3 = frame
    rng = np.random.default_rng(seed)
    main, side = [np.isin(ids, g) for g in cohort]
    assert main.sum() == len(cohort[0]) and side.sum() == len(cohort[1])
    first = np.isin(ids, split)
    mass = s["mass_msun"]
    vel = s["velocity_kms"][:, (v + 2) % 3]
    xy = s["xyz_kpc"][:, [v, (v + 1) % 3]] / STEP
    pix = np.floor(xy * 2 + 96).astype(int)
    inside = ((pix >= 0) & (pix < 192)).all(1)
    loc = pix[:, 0] + 192 * pix[:, 1]

    def src(use):
        take = use & inside
        return np.array(
            [
                np.bincount(loc[take], (mass * q)[take], minlength=192**2).reshape(
                    192, 192
                )
                for q in (1, s["age_gyr"], s["metallicity"], vel, vel**2)
            ]
        )

    grids = np.stack([src(first), src(~first)])
    a = t["ssp"]
    h, w = a.shape[1:]
    cx, cy = float(t["cx"]), float(t["cy"])
    yy, xx = np.indices((h, w))
    x, y = (xx - cx) * STEP, (yy - cy) * STEP
    r = np.hypot(x, y)
    ok = (
        (a[1] > 0)
        & (a[19] > 0)
        & (a[6] > 0)
        & (a[7] <= 1)
        & (a[14] <= 100)
        & (a[16] <= 100)
        & np.isfinite(a[[20, 7, 10, 14, 16]]).all(0)
    )
    seg = a[1][ok].astype(int)
    err = np.maximum(FLOOR[:, None], a[[20, 7, 10, 14, 16]][:, ok])
    noise = rng.normal(size=(5, seg.max() + 1))
    grid = np.full((h, w), -1)
    grid[ok] = np.arange(ok.sum())
    central = r[ok] < r3 / 6
    band = (r[ok] >= r3 / 12).astype(int)
    aperture = r[ok] < 4
    jitter = rng.normal(size=xy.shape)
    scores = []
    feats = []
    counts = []
    for f in FWHM:
        sigma = f / 2.35482 / STEP
        tx, ty = kernel(w, cx, sigma), kernel(h, cy, sigma)
        raw = (ty @ grids @ tx.T)[..., ok]

        def images(z):
            _, b, _, _, d = maps(z, seg, err, noise)
            return b + ERROR[:, None, None] * d

        feats.append(
            features(
                images(raw.sum(0))[..., aperture], x[ok][aperture], y[ok][aperture]
            )
        )
        u, b = np.rint(xy + sigma * jitter + [cx, cy]).astype(int).T
        idx = grid[b.clip(0, h - 1), u.clip(0, w - 1)]
        use = (
            (u >= 0)
            & (b >= 0)
            & (u < w)
            & (b < h)
            & (idx >= 0)
            & central[idx]
            & (main | side)
        )
        n = [(use & g).sum() for g in [main, side]]
        counts.append(n)
        z = np.full((len(ERROR), 5, 2), np.nan)
        if min(n) >= 20:
            remap = np.cumsum(central) - 1
            hist = 0
            for rawhalf, evaluate in zip(raw, [~first, first]):
                m = use & evaluate
                im = images(rawhalf)[..., central].reshape(-1, central.sum())
                hist += histogram(
                    im,
                    band[central],
                    rawhalf[0, central],
                    remap[idx[m]],
                    mass[m],
                    side[m],
                    rng,
                )[0]
            info = js(hist) - js(hist.reshape(-1, N + 1, 2, 2, 4).sum(-1))
            assert np.isfinite(info).all()
            z = np.stack([info[:, 0], info[:, 1:].mean(1)], -1).reshape(
                len(ERROR), 5, 2
            )
        scores.append(z)
    return scores, feats, counts


def event(rows):
    r = rows[0]
    sid = int(r["sid"])
    with h5py.File(ROOT / f"data/{r['source']}/raw/{sid}_tree.h5") as tree:
        frames = [snapshot(s, tree) for s in rows]
    with h5py.File(ROOT / f"data/track/events/{r['donor']}.h5") as f:
        cohort = [f[k][:] for k in ["main", "side"]]
    unique = np.unique(np.concatenate([frame[0] for frame in frames]))
    split = unique[np.random.default_rng([46, sid]).random(len(unique)) < 0.5]
    choices = np.random.default_rng([467, sid]).choice(15, 3, replace=False)
    names = read(OLD / "templates.csv")
    ts = [dict(np.load(OBS / f"raw/{names[j]['template']}.npz")) for j in choices]
    vals = [
        measure(frame, cohort, split, t, v, [468, sid, int(row["snap"]), v])
        for row, frame in zip(rows, frames)
        if float(row["target"]) in TIMES
        for v, t in enumerate(ts)
    ]
    return tuple(np.array(a).reshape(4, 3, *np.shape(a[0])) for a in zip(*vals))


if __name__ == "__main__":
    plan = {(r["donor"], float(r["target"])): r for r in read(TRACK / "epochs.csv")}
    groups = {}
    index = []
    for r in read(BASE / "epochs.csv"):
        time = float(r["target"])
        groups.setdefault(r["donor"], []).append(plan[r["donor"], time])
        if time in TIMES:
            index.append(
                {
                    k: r[k]
                    for k in [
                        "sid",
                        "donor",
                        "group",
                        "mu",
                        "target",
                        "elapsed",
                        "radius",
                        "snap",
                        "redshift",
                        "stellar_in_half",
                    ]
                }
            )
    assert [r["target"] for r in index] == [str(float(t)) for t in TIMES] * len(groups)
    save(OUT / "index.csv", index)
    with ProcessPoolExecutor(7) as pool:
        results = []
        for j, res in enumerate(pool.map(event, groups.values())):
            results.append(res)
            if j % 10 == 0:
                print(j, flush=True)
    score, feat, n = map(np.array, zip(*results))
    assert np.isfinite(feat).all()
    np.savez_compressed(
        DATA / "grid.npz",
        score=score.astype("f4"),
        features=feat.astype("f4"),
        counts=n,
        fwhm=FWHM,
        error=ERROR,
    )
