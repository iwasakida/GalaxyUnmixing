"""Recompute bit scores from archived histograms and check CV membership."""

import hashlib
import json

import h5py
import numpy as np
from memory_bits import FIELDS, conditional
from memory_events import DATA, OUT, ROOT, read


def main():
    events = read(OUT / "bits.csv")
    cv = np.load(DATA / "count_cv.npz")
    assert len(events) == 291 and len({r["sid"] for r in events}) == 220
    assert all(np.array_equal(np.bincount(f), np.repeat(44, 5)) for f in cv["fold"])
    assert cv["pred"].shape == (20, 220, 6) and np.isfinite(cv["pred"]).all()
    with h5py.File(DATA / "origin_bins.h5") as f:
        for r, z in zip(events, f["counts"], strict=True):
            obs = conditional(z).mean(0)
            np.testing.assert_allclose(
                obs[:, 0] - obs[:, 1:].mean(1),
                [float(r[k]) for k in FIELDS],
                atol=1e-11,
            )
    for name in ["split_bits", "events"]:
        assert [(r["sid"], r["donor"]) for r in events] == [
            (r["sid"], r["donor"]) for r in read(OUT / f"{name}.csv")
        ]
    paths = [
        ROOT / "MEMORY_PROTOCOL.md",
        *sorted((ROOT / "scripts").glob("memory*.py")),
        *sorted(OUT.glob("*.csv")),
        *sorted(DATA.glob("*.*")),
    ]
    (OUT / "audit.json").write_text(
        json.dumps(
            {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
