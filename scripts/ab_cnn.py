"""Seed-matched CNNs with an internal validation split and full refit."""

import json
import os

import numpy as np
import torch
from ab_data import DATA, SEEDS, SETS, normalized, scalars
from torch import nn

torch.set_num_threads(4)
DEVICE = os.environ.get(
    "AB_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"
)
FULL = np.arange(165)
TEST = np.arange(165, 220)


class Model(nn.Module):
    def __init__(self, nmeta, nim):
        super().__init__()
        layers = []
        c = nim
        if nim:
            for width in (32, 64, 128):
                layers.extend(
                    [nn.Conv2d(c, width, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2)]
                )
                c = width
            layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten()])
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(nmeta + c, 1)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.weight[:, :nmeta].zero_()

    def forward(self, x, z):
        return self.out(
            torch.cat([z, self.body(x)], 1) if len(self.body) else z
        ).flatten()


def scramble(a, seed):
    yy, xx = np.indices((64, 64))
    rings = np.hypot(xx - 31.5, yy - 31.5).astype(int).ravel()
    bins = [np.flatnonzero(rings == k) for k in np.unique(rings)]
    rng = np.random.default_rng(seed)
    result = np.empty_like(a)
    for i, view in enumerate(a.reshape(-1, 6, 4096)):
        order = np.arange(4096)
        for b in bins:
            order[b] = rng.permutation(b)
        result.reshape(-1, 6, 4096)[i] = view[:, order]
    return result


def fit(x, z, y, train, valid, seed, epochs):
    torch.manual_seed(seed)
    net = Model(z.shape[1], x.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    target = torch.as_tensor(np.repeat(y, 3), dtype=torch.float32, device=DEVICE)
    ix = (train[:, None] * 3 + np.arange(3)).ravel()
    vi = torch.as_tensor((valid[:, None] * 3 + np.arange(3)).ravel(), device=DEVICE)
    rng = np.random.default_rng(seed)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        batches = torch.as_tensor(rng.permutation(ix), device=DEVICE).split(32)
        for b in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[b], z[b]), target[b])
            loss.backward()
            optimizer.step()
        if len(valid):
            net.eval()
            with torch.no_grad():
                v = loss_fn(net(x[vi], z[vi]), target[vi]).item()
            assert np.isfinite(v)
            history.append(v)
            if v < best:
                best, best_epoch = v, epoch
            if epoch - best_epoch >= 8:
                break
    if len(valid):
        return int(np.argmin(history)) + 1, history
    net.eval()
    with torch.no_grad():
        preds = (
            torch.cat([net(x[k : k + 32], z[k : k + 32]) for k in range(0, len(z), 32)])
            .sigmoid()
            .cpu()
            .numpy()
            .reshape(-1, 3)
        )
    assert np.isfinite(preds).all()
    return net.cpu().state_dict(), preds


def run():
    d = np.load(DATA / "inputs.npz")
    tr, val, y, meta, maps = [d[k] for k in ["train", "val", "y", "meta", "maps"]]
    inner, _ = normalized(maps, tr)
    outer, stats = normalized(maps, FULL)
    dest = DATA / "cnn"
    dest.mkdir(exist_ok=True)
    print(DEVICE, flush=True)
    for name in [*SETS, "scramble", "permute"]:
        channels = [] if name == "base" else [*SETS.get(name, SETS["all"]), 5]
        for seed in SEEDS:
            for with_d in (0, 1):
                path = dest / f"{name}_{with_d}_{seed}.pt"
                if path.exists():
                    continue
                epochs = 50
                for idx, images in [(tr, inner), (FULL, outer)]:
                    labels = y.copy()
                    if name == "permute":
                        labels[idx] = np.random.default_rng(seed).permutation(y[idx])
                    z = torch.as_tensor(
                        np.repeat(scalars(meta, with_d, idx), 3, axis=0), device=DEVICE
                    )
                    a = scramble(images, seed) if name == "scramble" else images
                    x = torch.as_tensor(
                        np.ascontiguousarray(
                            a[:, :, channels].reshape(660, len(channels), 64, 64)
                        ),
                        device=DEVICE,
                    )
                    if idx is tr:
                        epochs, history = fit(x, z, labels, tr, val, seed, epochs)
                    else:
                        weights, p = fit(
                            x, z, labels, FULL, np.array([], dtype=int), seed, epochs
                        )
                torch.save(
                    {
                        "weights": weights,
                        "epochs": epochs,
                        "loss": history,
                        "pred": torch.from_numpy(p[TEST]),
                        "stats": stats,
                        "channels": channels,
                        "device": DEVICE,
                    },
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)
                print(name, seed, with_d, epochs, flush=True)
    (dest / "config.json").write_text(
        json.dumps({"torch": torch.__version__, "device": DEVICE})
    )


if __name__ == "__main__":
    run()
