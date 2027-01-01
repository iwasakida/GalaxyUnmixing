"""Project the common 3D aperture into physical, unstandardized maps."""

import csv
import json
import sys

import h5py
import numpy as np
from dev import DEV, IDS, OUT, ROOT
from scipy.optimize import linear_sum_assignment

DERIVED = DEV / "derived"
VIEWS = {"xy": (0, 1, 2), "yz": (1, 2, 0), "zx": (2, 0, 1)}
SIZE = 64


def classify(amounts, numbers, total):
    order = np.argsort(-amounts, kind="stable")
    q = amounts[order] / amounts.sum() if amounts.sum() > 0 else np.zeros(len(order))
    if amounts.sum() / total < 0.1:
        return "below_10pct"
    if np.any(numbers[order][q >= 0.2] < 100):
        return "few_particles"
    if q[2] >= 0.2:
        return "three_plus"
    if q[0] >= 0.8 and q[1] < 0.2:
        return "one"
    if q[1] >= 0.2 and q[0] + q[1] >= 0.8:
        return "two"
    return "boundary"


def assess(sid, mass, host, donor, official, whole, checked):
    total = mass.sum()
    unknown = mass[host == -1].sum()
    keys, ix, numbers = np.unique(
        donor[donor != -1], return_inverse=True, return_counts=True
    )
    amounts = np.bincount(ix, weights=mass[donor != -1], minlength=len(keys))
    order = np.argsort(-amounts)
    keys = keys[order]
    amounts = np.r_[amounts[order], 0.0, 0.0, 0.0]
    numbers = np.r_[numbers[order], 0, 0, 0]
    D = amounts.sum()
    q = amounts / D if D > 0 else amounts
    baseline = classify(amounts, numbers, total)
    trials = []
    for rank in [0, 1, len(keys)]:
        alt = amounts.copy()
        count = numbers.copy()
        alt[rank] += unknown
        count[rank] += (host == -1).sum()
        trials.append(classify(alt, count, total))
    ref = official["StellarMassFromCompletedMergers"] / official["StellarMassTotal"]
    decision = baseline
    if unknown / total > 0.05 or whole[0] > 0.05 or abs(whole[1] - ref) > 0.05:
        decision = "coverage"
    elif any(x != baseline for x in trials):
        decision = "unstable"
    record = {
        "sid": sid,
        "scope_stars": len(mass),
        "M": total,
        "D": D,
        "D_over_M": D / total,
        "unknown": unknown / total,
        "other": "not_resolved",
        "whole_unknown": whole[0],
        "whole_fraction": whole[1],
        "official": ref,
        "checked": checked,
        "donors": len(keys),
        "q1": q[0],
        "q2": q[1],
        "q3": q[2],
        "n1": numbers[0],
        "n2": numbers[1],
        "base": baseline,
        "add_first": trials[0],
        "add_second": trials[1],
        "add_new": trials[2],
        "decision": decision,
    }
    return record, keys, q[: len(keys)]


def project(data, labels, radius, view, sign=1):
    x, y, z = VIEWS[view]
    pix = np.floor((data["xyz_kpc"][:, [y, x]] / radius + 1) * SIZE / 2).astype(int)
    index = np.ravel_multi_index(pix.clip(0, SIZE - 1).T, (SIZE, SIZE))
    mass = data["mass_msun"]

    def grid(weights):
        return np.bincount(index, weights=weights, minlength=SIZE**2).reshape(
            SIZE, SIZE
        )

    m = grid(mass)

    def mean(values):
        return np.divide(grid(mass * values), m, out=np.zeros_like(m), where=m > 0)

    v = data["velocity_kms"][:, z] * sign
    avg = mean(v)
    std = np.sqrt(mean((v - avg.ravel()[index]) ** 2))
    features = np.stack(
        [
            m / (2 * radius / SIZE) ** 2,
            mean(data["age_gyr"]),
            mean(data["metallicity"]),
            avg,
            std,
        ]
    )
    targets = np.stack([grid(mass * (labels == i)) for i in range(labels.max() + 1)])
    assert np.all(np.isfinite(features))
    assert np.allclose(targets.sum(axis=0), m, rtol=1e-11, atol=1e-8)
    assert np.isclose(m.sum(), mass.sum(), rtol=1e-12)
    return features, m > 0, targets


def make(sid, official, directory=DERIVED):
    with (
        h5py.File(directory / f"stars_{sid}.h5") as s,
        h5py.File(directory / f"origins_{sid}.h5") as o,
    ):
        assert np.array_equal(s["particle_id"][:], o["particle_id"][:])
        keep = s["inside_3rhalf"][:]
        radius = 3 * s.attrs["rhalf_kpc"]
        data = {
            k: s[k][:][keep]
            for k in ["xyz_kpc", "mass_msun", "velocity_kms", "age_gyr", "metallicity"]
        }
        host = o["host_node"][:]
        donor = o["donor_id"][:]
        mass = s["mass_msun"][:]
        whole = (
            mass[host == -1].sum() / mass.sum(),
            mass[donor != -1].sum() / mass.sum(),
        )
        ranges = json.loads(o.attrs["merger_gyr"])
        record, keys, q = assess(
            sid,
            mass[keep],
            host[keep],
            donor[keep],
            official,
            whole,
            len(o["checked_nodes"]),
        )
        host = host[keep]
        donor = donor[keep]
    # Channels 0/1/2... are main, unresolved, then individual donors.
    labels = np.where(host == -1, 1, 0)
    for rank, key in enumerate(keys):
        labels[donor == key] = rank + 2
    target = directory / f"maps_{sid}.h5"
    with h5py.File(target.with_suffix(".tmp"), "w") as f:
        f.attrs["radius_kpc"] = radius
        f.attrs["sid"] = sid
        f.attrs["input_names"] = (
            "Msun/kpc^2,age_Gyr,Z_mass_fraction,vlos_km/s,sigma_km/s"
        )
        f.attrs["components"] = "main,unknown,donors in decreasing aperture mass"
        f.attrs["teacher"] = "main,major donors q>=0.2,rest including unknown"
        f["donor_id"] = keys
        f["donor_fraction"] = q
        f["merger_lookback_gyr"] = np.array([ranges[str(k)] for k in keys]).reshape(
            -1, 2
        )
        n = int(sum(q >= 0.2))
        for view in VIEWS:
            X, mask, T = project(data, labels, radius, view)
            flipped = project(data, labels, radius, view, -1)[0]
            flipped[3] *= -1
            assert np.allclose(X, flipped, atol=1e-10)
            rest = T[1] + T[2 + n :].sum(axis=0)
            teacher = np.concatenate([T[:1], T[2 : 2 + n], rest[None]])
            assert np.allclose(teacher.sum(axis=0), T.sum(axis=0), rtol=1e-11)
            g = f.create_group(view)
            for key, arr in [
                ("input", X),
                ("valid", mask),
                ("components", T),
                ("teacher", teacher),
            ]:
                g.create_dataset(key, data=arr, compression="gzip", shuffle=True)
    target.with_suffix(".tmp").replace(target)
    return record


def pair(rows, output=OUT / "pairs.csv"):
    a = [r for r in rows if r["decision"] == "one"]
    b = [r for r in rows if r["decision"] == "two"]
    pairs = []
    if a and b:
        x, y = [np.log10([[r["M"], r["D"]] for r in subset]) for subset in (a, b)]
        delta = np.abs(x[:, None] - y[None, :])
        cost = np.where(delta.max(axis=2) <= 0.1, delta.sum(axis=2), 1e4)
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1e4:
                pairs.append([a[i]["sid"], b[j]["sid"], *delta[i, j]])
    with output.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["one", "two", "delta_logM", "delta_logD"])
        writer.writerows(pairs)


if __name__ == "__main__":
    assembly = json.loads((DEV / "raw/assembly.json").read_text())
    rows = []
    for sid in list(map(int, sys.argv[1:])) or IDS:
        r = make(sid, assembly[str(sid)])
        print(
            sid,
            *(
                round(float(r[k]), 4)
                for k in ["D_over_M", "unknown", "whole_unknown", "q1", "q2"]
            ),
            r["decision"],
            flush=True,
        )
        rows.append(r)
    if len(rows) == len(IDS):
        with (ROOT / "results/selection.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pair(rows)
