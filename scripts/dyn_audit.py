"""Verify input order, held-out metrics, radial counts and fit consistency."""

import hashlib
import json

import h5py
import numpy as np
from dyn_models import DATA, OUT, input_data, read
from dyn_radial import ROOT


def run():
    info, y, t = input_data()
    folds = read(OUT / "folds.csv")
    assert len(folds) == 162 and len({r["sid"] for r in folds}) == 141
    assert [r["donor"] for r in folds] == [r["donor"] for r in info]
    sets = [{r["sid"] for r in folds if int(r["fold"]) == k} for k in range(5)]
    assert sum(map(len, sets)) == 141
    d = np.load(DATA / "predictions.npz")
    np.testing.assert_allclose(d["observed"], y)
    assert np.isfinite(y[:, :9]).all() and np.isfinite(y[:, 10, 0]).sum() == 53
    for k in ["dyn", "integral", "elapsed"]:
        assert np.all(np.diff(t[k][:, :9], axis=1) > 0)
    for r in read(OUT / "scores.csv"):
        if r["ratio"] != "-1" or r["field"] != "pooled":
            continue
        cols = slice(1, 9) if r["period"] == "post" else slice(9, 11)
        pred = d["_".join(r[k] for k in ["clock", "axis", "model"])]
        complete = np.isfinite(y[:, cols]).all(axis=(1, 2))
        assert int(complete.sum()) == int(r["events"])
        assert np.isclose(
            np.mean((pred[complete, cols] - y[complete, cols]) ** 2) ** 0.5,
            float(r["rmse"]),
        )
    fits = {
        (r["clock"], r["field"], r["group"]): float(r["scale"])
        for r in read(OUT / "fits.csv")
        if r["model"] == "floor" and r["axis"] == "ratio"
    }
    for r in read(OUT / "scales.csv"):
        assert np.isclose(fits[r["clock"], r["field"], r["group"]], float(r["scale"]))
    with h5py.File(DATA / "annuli.h5") as f:
        counts = f["counts"][:]
        values = f["information"][:]
        assert counts.shape == (1612, 3, 4, 2)
        assert np.array_equal(
            counts.min(-1) >= 20, np.isfinite(values).all(axis=(-2, -1))
        )
        assert np.nanmin(values) > -1e-8 and np.nanmax(values) <= 1 + 1e-8
    rows = read(OUT / "radial.csv")
    assert len(rows) == 1612 * 8
    for cut in [20, 50]:
        mask = counts.min(-1) >= cut
        assert np.array_equal(
            mask.sum(1).ravel(), [int(r["views"]) for r in rows if int(r["cut"]) == cut]
        )
    files = [
        ROOT / "DYNAMICS_PROTOCOL.md",
        *sorted((ROOT / "scripts").glob("dyn_*.py")),
        *sorted(OUT.glob("*.csv")),
        *sorted(DATA.glob("*.*")),
    ]
    (OUT / "audit.json").write_text(
        json.dumps(
            {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files
            },
            indent=2,
        )
    )
    print("Verified 162 events, 141 hosts, 1612 epochs, 5 folds, 45 scales.")


if __name__ == "__main__":
    run()
