"""Paired bootstrap on the same 42 negative and 13 positive holdout galaxies."""

import csv
import hashlib
import json

import numpy as np
import torch
from ab_data import DATA, OUT, ROOT, SEEDS, SETS, VIEWS, save
from sklearn.metrics import roc_auc_score

MODELS = ("LR", "RF", "XGB", "CNN")
ORDER = ("base", "density", "da", "daz", "dazv", "all")


def load():
    tab = np.load(DATA / "tab.npz")
    out = {}
    for model in MODELS:
        for d in (0, 1):
            for name in [*SETS, "permute"] + (["scramble"] if model == "CNN" else []):
                values = []
                for seed in SEEDS:
                    if model == "CNN":
                        w = torch.load(
                            DATA / f"cnn/{name}_{d}_{seed}.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                        assert w["epochs"] == np.argmin(w["loss"]) + 1
                        assert w["weights"]["out.weight"].shape[1] == 2 + d + 128 * (
                            name != "base"
                        )
                        p = w["pred"].numpy().astype(float)
                    else:
                        p = tab[f"{model}_{name}_{d}_{seed}"][:, None]
                    assert len(p) == 55 and ((p >= 0) & (p <= 1)).all()
                    values.append(p)
                out[model, d, name] = np.stack(values)
    return out


def auc_boot(y, p, rng):
    a, b = [np.where(y == k)[0] for k in (0, 1)]
    i, j = [rng.choice(v, (10000, len(v))) for v in (a, b)]
    neg = p[i]
    pos = p[j]
    wins = (pos[:, :, None] > neg[:, None, :]).mean((1, 2)) + 0.5 * (
        pos[:, :, None] == neg[:, None, :]
    ).mean((1, 2))
    return np.stack(
        [wins, ((p[np.column_stack([i, j])] - y[np.column_stack([i, j])]) ** 2).mean(1)]
    )


def metric(y, p):
    return np.array([roc_auc_score(y, p), np.mean((y - p) ** 2)])


def main():
    with (OUT / "split.csv").open() as f:
        rows = list(csv.DictReader(f))[165:]
    y = np.array([int(r["y"]) for r in rows])
    pred = load()
    individual = []
    metrics = []
    perseed = []
    calibration = []
    estimates = {}
    boot = {}
    for key, values in pred.items():
        model, d, name = key
        info = {"model": model, "D": d, "input": name}
        avg = values.mean((0, 2))
        est = estimates[key] = metric(y, avg)
        z = boot[key] = auc_boot(y, avg, np.random.default_rng(46))
        lo, hi = np.quantile(z, [0.025, 0.975], axis=1)
        metrics.append(
            {
                **info,
                "auc": est[0],
                "brier": est[1],
                "auc_lo": lo[0],
                "auc_hi": hi[0],
                "brier_lo": lo[1],
                "brier_hi": hi[1],
                "mean_p": avg.mean(),
                "accuracy": np.mean((avg >= 0.5) == y),
            }
        )
        for i in range(5):
            ix = np.minimum((avg * 5).astype(int), 4) == i
            if ix.any():
                calibration.append(
                    {
                        **info,
                        "bin": i,
                        "n": int(ix.sum()),
                        "mean_p": avg[ix].mean(),
                        "observed": y[ix].mean(),
                    }
                )
        for seed, v in zip(SEEDS, values):
            for j, p in enumerate([v.mean(1), *v.T] if model == "CNN" else [v.mean(1)]):
                m = metric(y, p)
                perseed.append(
                    {
                        **info,
                        "seed": seed,
                        "view": (["mean"] + VIEWS)[j],
                        "auc": m[0],
                        "brier": m[1],
                    }
                )
        for i, r in enumerate(rows):
            individual.append(
                {
                    **info,
                    "sid": r["sid"],
                    "target": y[i],
                    "p": avg[i],
                    **{f"p{s}": v[i].mean() for s, v in zip(SEEDS, values)},
                }
            )
    gains = []

    def compare(kind, base, end):
        diff = (estimates[end] - estimates[base]) * [1, -1]
        samples = (boot[end] - boot[base]) * np.array([[1], [-1]])
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=1)
        gains.append(
            {
                "contrast": kind,
                "model": end[0],
                "D": end[1],
                "ref_model": base[0],
                "ref_D": base[1],
                "ref_input": base[2],
                "input": end[2],
                "auc_gain": diff[0],
                "auc_lo": lo[0],
                "auc_hi": hi[0],
                "brier_gain": diff[1],
                "brier_lo": lo[1],
                "brier_hi": hi[1],
            }
        )

    for k in pred:
        model, d, name = k
        if d:
            compare("add_D", (model, 0, name), k)
        if name != "base":
            compare("vs_base", (model, d, "base"), k)
        if name not in ("base", "mask"):
            compare("vs_mask", (model, d, "mask"), k)
        if name in ORDER[1:]:
            compare("step", (model, d, ORDER[ORDER.index(name) - 1]), k)
        if name in ("permute", "scramble"):
            compare("control", k, (model, d, "all"))
        if model != "LR" and name != "scramble":
            compare("vs_LR", ("LR", d, name), k)
    for fname, data in [
        ("metrics", metrics),
        ("contrasts", gains),
        ("predictions", individual),
        ("seeds", perseed),
        ("calibration", calibration),
    ]:
        save(fname + ".csv", data)
    files = [
        ROOT / "ABLATION_PROTOCOL.md",
        OUT / "split.csv",
        *sorted((ROOT / "scripts").glob("ab_*.py")),
        *sorted(DATA.rglob("*.*")),
    ]
    (OUT / "hashes.json").write_text(
        json.dumps(
            {
                str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in files
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
