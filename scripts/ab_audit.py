"""Replay CNN checkpoints on CPU, cross-check old LR and all D exclusions."""

import csv
import json

import numpy as np
import torch
from ab_cnn import FULL, TEST, Model, scramble
from ab_data import DATA, OUT, ROOT, SEEDS, SETS, normalized, scalars
from ab_tab import design


def audit():
    inputs = np.load(DATA / "inputs.npz")
    meta = inputs["meta"]
    assert np.array_equal(np.sort(np.r_[inputs["train"], inputs["val"]]), FULL)
    poisoned = meta.copy()
    poisoned[:, 2] = np.nan
    features = np.load(DATA / "features.npy")
    for k in SETS:
        np.testing.assert_array_equal(
            design(meta, features, 0, k), design(poisoned, features, 0, k)
        )
    maps, _ = normalized(inputs["maps"], FULL)
    maxerr = 0
    records = []
    for path in sorted((DATA / "cnn").glob("*.pt")):
        name, d, seed = path.stem.split("_")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        channels = ck["channels"]
        assert channels == ([] if name == "base" else [*SETS.get(name, SETS["all"]), 5])
        net = Model(2 + int(d), len(channels))
        net.load_state_dict(ck["weights"])
        net.eval()
        m = scramble(maps, int(seed)) if name == "scramble" else maps
        z = scalars(meta if int(d) else poisoned, int(d), FULL)
        x = torch.tensor(m[TEST][:, :, channels].reshape(165, len(channels), 64, 64))
        with torch.no_grad():
            p = (
                net(x, torch.tensor(np.repeat(z[TEST], 3, axis=0)))
                .sigmoid()
                .reshape(-1, 3)
            )
        err = float(torch.max(torch.abs(p - ck["pred"])))
        assert err < 1e-4, (path, err)
        maxerr = max(maxerr, err)
        records.append(ck["epochs"])
    assert len(records) == 78
    tab = np.load(DATA / "tab.npz")
    assert len(tab.files) == 216
    with (ROOT / "results/curve/predictions.csv").open() as f:
        old = {r["model"]: r for r in csv.DictReader(f) if r["seed"] == "0"}
    with (OUT / "split.csv").open() as f:
        ids = [r["sid"] for r in csv.DictReader(f) if r["test"] == "1"]
    errors = {}
    for k, m in [("base", "control"), ("density", "spatial")]:
        truth = np.array([float(old[m][i]) for i in ids])
        diff = np.max(abs(truth - tab[f"LR_{k}_1_{SEEDS[0]}"]))
        errors[k] = float(diff)
        assert diff < 1e-5
    report = {
        "cnn_replays": len(records),
        "cnn_max_delta": maxerr,
        "tab_models": len(tab.files),
        "lr_max_delta": errors,
    }
    print(report)
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    audit()
