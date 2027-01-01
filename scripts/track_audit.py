"""Verify ancestry, post-merger timestamps, cohort tags and coverage."""

import hashlib
import json
from collections import Counter

import h5py
import numpy as np
from track_fetch import DATA, OUT, RAW, ROOT, TIME, path, read, save, schedule
from track_measure import tags


def run():
    events = read(ROOT / "results/memory/events.csv")
    plan = read(OUT / "epochs.csv")
    assert {p for p in RAW.glob("*.h5")} == {
        path(r) for r in plan if int(r["snap"]) != 99
    }
    selection = read(OUT / "selection.csv")
    series = read(OUT / "series.csv")
    keys = {e["donor"]: e for e in events}
    assert len(selection) == len({r["donor"] for r in plan}) == 165
    for s in selection:
        e = keys[s["donor"]]
        group = [r for r in plan if r["donor"] == s["donor"]]
        assert [(int(r["snap"]), int(r["sub"])) for r in group] == [
            (r["snap"], r["sub"]) for r in schedule(e)
        ]
        with h5py.File(DATA / "events" / f"{s['donor']}.h5") as f:
            for k, origin in zip(("main", "side"), tags(e)):
                assert len(f[k]) == int(s[k]) and np.isin(f[k][:], origin).all()
            assert not np.intersect1d(f["main"][:], f["side"][:]).size
        rows = [r for r in series if r["donor"] == s["donor"]]
        if s["status"] != "ok":
            assert not rows
            continue
        assert len(rows) == len(group)
        for r in rows:
            assert np.isclose(
                float(e["lo"]) - TIME[int(float(r["snap"]))], float(r["elapsed"])
            )
            for k in ["main", "side"]:
                assert int(float(r["n_" + k])) == int(s[k]) >= 100
            assert all(np.isfinite(float(z)) for z in r.values())
    summary = []
    for j in range(3):
        selected = [
            s for s in selection if np.digitize(float(s["mu"]), [0.25, 0.5]) == j
        ]
        valid = [s for s in selected if s["status"] == "ok"]
        sub = [r for r in series if np.digitize(float(r["mu"]), [0.25, 0.5]) == j]
        summary.append(
            {
                "group": ["low", "mid", "high"][j],
                "scheduled": len(selected),
                "valid": len(valid),
                "retention_main": np.median(
                    [int(s["main"]) / int(s["main0"]) for s in valid]
                ),
                "retention_side": np.median(
                    [int(s["side"]) / int(s["side0"]) for s in valid]
                ),
                "coverage_main": np.median([float(r["cover_main"]) for r in sub]),
                "coverage_side": np.median([float(r["cover_side"]) for r in sub]),
            }
        )
    save(OUT / "coverage.csv", summary)
    files = [
        ROOT / "TRACK_PROTOCOL.md",
        *sorted((ROOT / "scripts").glob("track*.py")),
        *sorted(OUT.glob("*.csv")),
    ]
    report = {
        "frames": len(plan),
        "data_files": len({path(r) for r in plan}),
        "events": dict(Counter(s["status"] for s in selection)),
        "valid_epochs": len(series),
        "hosts": len({r["sid"] for r in series}),
        "hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k != "hashes"})


if __name__ == "__main__":
    run()
