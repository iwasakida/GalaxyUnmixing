"""Measure the seven image predictors of MergerMonger on mock SDSS r frames."""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from labelswap_render import OUT, ROOT, N, image
from photutils.segmentation import detect_sources, detect_threshold
from scipy.ndimage import find_objects, label, uniform_filter
from scipy.optimize import least_squares
from statmorph import SourceMorphology


class Morph(SourceMorphology):
    def _calculate_morphology(self):
        for field in [
            "gini",
            "m20",
            "concentration",
            "asymmetry",
            "smoothness",
            "sn_per_pixel",
        ]:
            getattr(self, field)

    def _check_segmaps(self):
        pass


def fit_n(img, m):
    # GALFIT-like unconvolved single Sersic plus sky, absolute pixel values.
    y, x = np.indices(img.shape)
    mask = (x - N / 2) ** 2 + (y - N / 2) ** 2 < min(N / 2, 4 * m.rhalf_ellip + 12) ** 2
    x, y = x[mask], y[mask]
    v = abs(img[mask])
    weight = 1 / np.sqrt(v.clip(0.001))

    def residual(p):
        cx, cy, r, n, q, theta, amp, bg = p
        u = x - cx
        t = y - cy
        c, s = np.cos(theta), np.sin(theta)
        r2 = (u * c + t * s) ** 2 + ((t * c - u * s) / q) ** 2
        return weight * (
            bg
            + amp
            * np.exp(
                -(2 * n - 1 / 3 + 0.01 / n) * (((r2 + 0.01) / r**2) ** (0.5 / n) - 1)
            )
            - v
        )

    start = [
        m.xc_centroid,
        m.yc_centroid,
        m.rhalf_ellip,
        2,
        1 - m.ellipticity_centroid,
        m.orientation_centroid,
        v.max() * 0.1,
        0.02,
    ]
    lo = [N / 2 - 10, N / 2 - 10, 0.6, 0.25, 0.1, -10, 0, 0]
    hi = [N / 2 + 10, N / 2 + 10, N / 2, 8, 1, 10, 50, 1]
    res = least_squares(
        residual, np.clip(start, lo, hi), bounds=(lo, hi), ftol=1e-5, max_nfev=50
    )
    return res.x[3] if res.success else np.nan


def measure(task, frame=None):
    sid, view, psf, noise = task
    row = {"sid": sid, "view": view, "psf": psf, "noise": noise}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            im = np.fliplr(
                np.rot90(image(sid, view, psf, noise) if frame is None else frame)
            )
            cam = im / 0.005
            seg = detect_sources(cam, detect_threshold(cam, nsigma=1.5), npixels=5)
            mask = (
                uniform_filter((seg.data == np.argmax(seg.areas) + 1).astype(float), 10)
                > 0.5
            )
            ids, _ = label(mask, np.ones((3, 3)))
            target = ids[N // 2, N // 2]
            if target == 0:
                raise ValueError("empty center")
            box = find_objects(ids)[target - 1]
            binary = ids[box] == target
            shape = np.sum(binary != binary[::-1, ::-1]) / binary.sum()
            m = Morph(cam, mask.astype(int), 1, gain=100, skybox_size=10)
            n = fit_n(im, m)
            try:
                stat_n = m.sersic_n
            except (ValueError, ArithmeticError, RuntimeError):
                stat_n = np.nan
            edge = any(s.start == 0 or s.stop == N for s in box)
            row.update(
                G=m.gini,
                M20=m.m20,
                C=m.concentration,
                A=m.asymmetry,
                S=m.smoothness,
                n=n,
                As=shape,
                stat_n=stat_n,
                sn=m.sn_per_pixel,
                edge=int(edge),
                flag=m.flag,
            )
    except (ValueError, RuntimeError, IndexError, ArithmeticError) as exc:
        row["error"] = str(exc)[:160]
    return row


if __name__ == "__main__":
    g = pd.read_csv(ROOT / "results/detection/galaxies.csv")
    with ProcessPoolExecutor(6) as pool:
        for name, psf, noise in [
            ("main", 1.4, 0.025),
            ("deep", 1.4, 0.015),
            ("blur", 1.8, 0.025),
        ]:
            path = OUT / f"{name}.csv"
            if path.exists():
                t = pd.read_csv(path)
                if "error" in t and t.error.notna().any():
                    retry = t[t.error.notna()]
                    rows = list(
                        pool.map(
                            measure,
                            [(s, v, psf, noise) for s, v in zip(retry.sid, retry.view)],
                        )
                    )
                    t = pd.concat(
                        [t.drop(index=retry.index), pd.DataFrame(rows)]
                    ).sort_values(["sid", "view"])
                    t.to_csv(path, index=False)
                continue
            tasks = [(s, v, psf, noise) for s in g.sid for v in range(3)]
            rows = list(pool.map(measure, tasks, chunksize=3))
            t = pd.DataFrame(rows)
            t.to_csv(path, index=False)
            print(name, t.count().to_dict(), flush=True)
