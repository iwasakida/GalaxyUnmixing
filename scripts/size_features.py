"""Use only projected total stellar density. No donor maps enter the features."""

import json

import h5py
import numpy as np
from count_data import physical
from dev_labels import validate_star_file
from scipy.optimize import linear_sum_assignment
from size_sample import DERIVED, OUT, RAW
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


def spatial(image):
    y, x = np.indices((64, 64)) - 31.5
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    density = image / image.sum()
    radial = np.bincount(
        np.minimum((r / 4).astype(int), 7).ravel(), density.ravel(), minlength=8
    )
    angular = []
    for k in range(4):
        ring = np.minimum((r / 8).astype(int), 3) == k
        w = density[ring] / max(density[ring].sum(), 1e-15)
        angular.extend(abs(w @ np.exp(1j * m * theta[ring])) for m in range(1, 5))
    return np.r_[radial, angular]


def load(sid, folder):
    with h5py.File(folder / f"stars_{sid}.h5") as f:
        keep = f["inside_3rhalf"][:]
        r = f.attrs["rhalf_kpc"]
        pos = f["xyz_kpc"][:][keep] / (3 * r)
        mass = f["mass_msun"][:][keep]
    pix = np.floor((pos + 1) * 32).astype(int).clip(0, 63)
    images = [
        np.bincount(64 * pix[:, j] + pix[:, i], mass, minlength=4096).reshape(64, 64)
        for i, j in [(0, 1), (1, 2), (2, 0)]
    ]
    assert np.allclose(np.sum(images, axis=(1, 2)), mass.sum(), rtol=1e-10)
    features = np.mean([spatial(image) for image in images], axis=0)
    assert np.isfinite(features).all()
    return r, mass.sum(), features


def record(sid, folder, labels, proxy=None):
    if folder == DERIVED:
        validate_star_file(sid, RAW, DERIVED, OUT)
    radius, total, features = load(sid, folder)
    if proxy is None:
        rec = json.loads((labels / f"label_{sid}.json").read_text())
        assert (
            rec["sid"] == sid
            and np.isclose(radius, rec["rhalf"])
            and np.isclose(total, rec["M"])
        )
        assert rec["decision"] in ["one", "two"]
        y = int(rec["decision"] == "two")
        m, d = np.log10([total, rec["D"]])
    else:
        y = proxy
        r = physical(sid)
        m, d = r["logm"], r["logd"]
    return np.r_[sid, y, m, d, np.log10(radius), features]


def predict(train, test, continuous=False):
    scaler = StandardScaler().fit(train[:, 2:5])
    a, b = [scaler.transform(z[:, 2:5]) for z in (train, test)]
    remove = LinearRegression().fit(a, train[:, 5:])
    resid = train[:, 5:] - remove.predict(a)
    norm = StandardScaler().fit(resid)
    x = np.c_[a, norm.transform(resid)]
    t = np.c_[b, norm.transform(test[:, 5:] - remove.predict(b))]
    result = {}
    for name, end in [("control", 3), ("radial", 11), ("spatial", 27)]:
        model = (
            Ridge(alpha=10)
            if continuous
            else LogisticRegression(alpha=10, max_iter=1000)
        )
        model.fit(x[:, :end], train[:, 1])
        result[name] = (
            model.predict(t[:, :end])
            if continuous
            else model.predict_proba(t[:, :end])[:, 1]
        )
    return result


def match(test):
    one, two = [np.where(test[:, 1] == k)[0] for k in (0, 1)]
    diff = np.abs(test[one, None, 2:5] - test[two, 2:5]) / [0.1, 0.1, 0.06]
    valid = (diff <= 1).all(axis=-1)
    cost = np.where(valid, (diff**2).sum(-1), 4 * len(test) + 1)
    i, j = linear_sum_assignment(cost)
    use = valid[i, j]
    return np.c_[one[i[use]], two[j[use]]]
