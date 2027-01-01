"""Paired, FoF-disjoint exploratory count experiment. Class 1 means two donors."""

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import h5py
import numpy as np
import scipy
import sklearn
import torch
from count_data import CANDIDATES, OUT, derived, save, split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

maps = import_module("04_maps")
SEEDS = (46, 47, 48)
PLANES = ("xy", "yz", "zx")
PARTS = ("train", "validation", "test")
METHODS = (
    "size_mass",
    "mass_diagnostic",
    "radial",
    "density",
    "population",
    "full",
    "shuffled",
    "permuted",
)
torch.set_num_threads(3)
torch.use_deterministic_algorithms(True)


def freeze():
    records = [json.loads(p.read_text()) for p in sorted(OUT.glob("label_*.json"))]
    fof = {int(r["sid"]): int(r["fof"]) for r in CANDIDATES}
    assert len(set(fof.values())) == len(fof)
    combined = {}
    for part in PARTS:
        rows = [r for r in records if split[r["sid"]] == part]
        path = OUT / f"{part}_pairs.csv"
        maps.pair(rows, path)
        pairs = list(csv.DictReader(path.open()))
        combined[part] = [int(p[key]) for p in pairs for key in ("one", "two")]
        assert len(set(combined[part])) == 2 * len(pairs)
        print(part, len(rows), len(pairs))
    save("selection.csv", records)
    return combined


def load_group(group):
    feature = []
    for sid in group:
        rec = json.loads((OUT / f"label_{sid}.json").read_text())
        with h5py.File(derived / f"maps_{sid}.h5") as f:
            assert f.attrs["sid"] == sid
            arr = np.stack([f[k + "/input"][:] for k in PLANES])
            valid = np.stack([f[k + "/valid"][:] for k in PLANES])
            totals = arr[:, 0].sum((1, 2)) * (f.attrs["radius_kpc"] / 32) ** 2
            assert np.allclose(totals, rec["M"], rtol=1e-9)
        feature.append(
            (
                arr,
                valid,
                [rec["M"], rec["rhalf"], rec["D"]],
                int(rec["decision"] == "two"),
            )
        )
    x, v, md, y = map(np.stack, zip(*feature))
    assert np.all(y == np.arange(len(y)) % 2)
    return x, v, np.log10(md), y


def prepare(groups):
    # Five continuous channels, fixed empty-pixel value, no truth-derived mask.
    yy, xx = np.indices((64, 64))
    radius = np.hypot(xx - 31.5, yy - 31.5)
    bins = np.minimum((radius / 4).astype(int), 7)
    profiles = {}
    arrays = {}
    for p, (x, mask, md, y) in groups.items():
        x = x.copy()
        x[:, :, 0] = np.log10(1.0 + x[:, :, 0])
        x[:, :, 2] = np.log10(x[:, :, 2].clip(1e-7))
        if p == "train":
            valid = x.transpose(0, 1, 3, 4, 2)[mask]
            mu = valid.mean(0)
            sd = valid.std(0).clip(1e-7)
        z = (x - mu[:, None, None]) / sd[:, None, None]
        z[:, :, 0] = x[:, :, 0] / sd[0]
        z *= mask[:, :, None]
        radial = []
        for b in range(8):
            select = (bins == b) & (radius <= 32)
            pop = mask[:, :, select].sum(-1).clip(1)
            features = z[:, :, :, select].sum(-1) / pop[:, :, None]
            features[:, :, 0] = z[:, :, 0, select].mean(-1)
            radial.append(features)
        profiles[p] = np.concatenate(radial, axis=-1)
        arrays[p] = z.astype("float32")
    return profiles, arrays, mu, sd


def scramble(arr, ids, seed):
    # Identical spatial permutation in all channels preserves local spectra.
    yy, xx = np.indices((64, 64))
    rings = np.hypot(xx - 31.5, yy - 31.5).astype(int).ravel()
    result = arr.copy()
    for i, sid in enumerate(ids):
        for view in range(3):
            rng = np.random.default_rng([seed, sid, view])
            order = np.arange(len(rings))
            for ring in np.unique(rings):
                band = np.flatnonzero(rings == ring)
                order[band] = rng.permutation(band)
            result[i, view] = arr[i, view].reshape(5, -1)[:, order].reshape(5, 64, 64)
    return result


def model(channels):
    layers = []
    for width in (32, 64, 128):
        layers.extend(
            [nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2)]
        )
        channels = width
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1)
    )


def infer(net, x):
    net.eval()
    with torch.no_grad():
        return net(x).sigmoid().reshape(-1, 3).numpy()


def train(net, x, y):
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    target = torch.tensor(np.repeat(y["train"], 3), dtype=torch.float32)
    best_loss = float("inf")
    log = []
    for epoch in range(1, 51):
        net.train()
        for batch in torch.randperm(len(target)).split(32):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x["train"][batch]).flatten(), target[batch]
            )
            loss.backward()
            optimizer.step()
        pred = infer(net, x["validation"]).mean(1).astype(float).clip(1e-7, 1 - 1e-7)
        val = y["validation"]
        score = -np.mean(val * np.log(pred) + (1 - val) * np.log1p(-pred))
        log.append(score)
        if score < best_loss:
            best_loss = score
            best = deepcopy(net.state_dict())
            best_epoch = epoch
        if epoch - best_epoch >= 8:
            break
    net.load_state_dict(best)
    return best_epoch, log


def run(groups, ids, folder):
    profiles, images, mu, sd = prepare(groups)
    np.savez(folder / "scaling.npz", mean=mu, std=sd)
    output = []
    histories = []
    y = {p: g[3] for p, g in groups.items()}
    for seed in SEEDS:
        for method in METHODS:
            pred = {}
            if method in ("size_mass", "mass_diagnostic"):
                columns = [0, 1] if method == "size_mass" else [0, 2]
                logistic = make_pipeline(StandardScaler(), LogisticRegression())
                logistic.fit(groups["train"][2][:, columns], y["train"])
                for p, g in groups.items():
                    prob = logistic.predict_proba(g[2][:, columns])[:, 1]
                    pred[p] = np.repeat(prob[:, None], 3, axis=1)
            elif method == "radial":
                gb = GradientBoostingClassifier(
                    n_estimators=60, max_depth=2, learning_rate=0.05, random_state=seed
                )
                gb.fit(profiles["train"].reshape(-1, 40), np.repeat(y["train"], 3))
                for p, z in profiles.items():
                    pred[p] = gb.predict_proba(z.reshape(-1, 40))[:, 1].reshape(-1, 3)
            else:
                channels = {"density": 1, "population": 3}.get(method, 5)
                torch.manual_seed(seed)
                x = {}
                for p, arr in images.items():
                    if method == "shuffled":
                        arr = scramble(arr, ids[p], seed)
                    x[p] = torch.from_numpy(
                        arr[:, :, :channels].reshape(-1, channels, 64, 64)
                    )
                labels = dict(y)
                if method == "permuted":
                    labels["train"] = np.random.default_rng(seed).permutation(
                        y["train"]
                    )
                net = model(channels)
                epoch, log = train(net, x, labels)
                histories.append(
                    {
                        "method": method,
                        "seed": seed,
                        "best_epoch": epoch,
                        "validation_loss": log,
                    }
                )
                torch.save(net.state_dict(), folder / f"{method}_{seed}.pt")
                for p in groups:
                    pred[p] = infer(net, x[p])
            for p in groups:
                if p == "train":
                    continue
                for i, sid in enumerate(ids[p]):
                    output.append(
                        {
                            "split": p,
                            "sid": sid,
                            "pair": i // 2,
                            "target": int(y[p][i]),
                            "method": method,
                            "seed": seed,
                            "xy": float(pred[p][i, 0]),
                            "yz": float(pred[p][i, 1]),
                            "zx": float(pred[p][i, 2]),
                            "mean": float(pred[p][i].mean()),
                        }
                    )
    (folder / "loss.json").write_text(json.dumps(histories, indent=2))
    return output


def paired_stats(prob, indices):
    # Resampling unit is a pair; compute all cross-pair comparisons for AUROC.
    negative, positive = prob[::2], prob[1::2]
    diff = positive[indices][:, :, None] - negative[indices][:, None, :]
    auc = ((diff > 0) + 0.5 * (diff == 0)).mean((1, 2))
    brier = ((negative**2 + (1 - positive) ** 2) / 2)[indices].mean(1)
    return auc, brier


def report(output, folder):
    metrics = []
    calibration = []
    differences = []
    for part in ("validation", "test"):
        rows = [r for r in output if r["split"] == part]
        if not rows:
            continue
        n = len(rows) // (2 * len(SEEDS) * len(METHODS))
        y = np.tile([0, 1], n)
        boot = np.random.default_rng(46).integers(n, size=(2000, n))
        for view in (*PLANES, "mean"):
            stats = {}
            for method in METHODS:
                probs = np.array(
                    [r[view] for r in rows if r["method"] == method]
                ).reshape(len(SEEDS), 2 * n)
                for seed, prob in [*zip(SEEDS, probs), ("ensemble", probs.mean(0))]:
                    auc = roc_auc_score(y, prob)
                    brier = np.mean((y - prob) ** 2)
                    metrics.append(
                        {
                            "split": part,
                            "method": method,
                            "view": view,
                            "seed": seed,
                            "pairs": n,
                            "auroc": auc,
                            "brier": brier,
                        }
                    )
                stats[method] = paired_stats(prob, boot)
                if view == "mean":
                    bins = np.minimum((prob * 5).astype(int), 4)
                    for j in range(5):
                        mask = bins == j
                        calibration.append(
                            {
                                "split": part,
                                "method": method,
                                "bin_start": j / 5,
                                "n": int(mask.sum()),
                                "predicted": prob[mask].mean() if mask.any() else "",
                                "observed": y[mask].mean() if mask.any() else "",
                            }
                        )
            for ref in METHODS:
                if ref == "full":
                    continue
                for pos, metric in enumerate(("auroc", "brier")):
                    delta = stats["full"][pos] - stats[ref][pos]
                    low, high = np.percentile(delta, [2.5, 97.5]) if n > 1 else ("", "")
                    point = {
                        r["method"]: r[metric]
                        for r in metrics
                        if r["split"] == part
                        and r["view"] == view
                        and r["seed"] == "ensemble"
                    }
                    differences.append(
                        {
                            "split": part,
                            "view": view,
                            "metric": metric,
                            "comparison": "full - " + ref,
                            "difference": point["full"] - point[ref],
                            "low": low,
                            "high": high,
                        }
                    )
    for name, rows in [
        ("metrics", metrics),
        ("predictions", output),
        ("calibration", calibration),
        ("differences", differences),
    ]:
        with (folder / f"{name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--pairs-only", action="store_true")
    args = parser.parse_args()
    ids = freeze()
    if args.pairs_only:
        raise SystemExit
    if not args.final:
        ids.pop("test")
    assert all(ids.values())
    folder = OUT / ("final" if args.final else "validation")
    folder.mkdir(exist_ok=True)
    freeze_path = folder / "frozen.json"
    config = {
        "ids": ids,
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seeds": list(SEEDS),
        "versions": [
            torch.__version__,
            np.__version__,
            sklearn.__version__,
            scipy.__version__,
        ],
    }
    if (
        args.final
        and freeze_path.exists()
        and json.loads(freeze_path.read_text()) != config
    ):
        raise RuntimeError("Frozen experiment differs")
    freeze_path.write_text(json.dumps(config, indent=2))
    groups = {p: load_group(group) for p, group in ids.items()}
    report(run(groups, ids, folder), folder)
