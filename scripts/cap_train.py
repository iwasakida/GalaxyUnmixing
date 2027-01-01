"""Independent fits for each observing condition and each fixed Step 8 fold."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from cap_maps import DATA, ERROR, FRONT, GRID, read


def inputs():
    rows = read(FRONT / "index.csv")
    split = read(FRONT / "split.csv")
    assert [s["donor"] for s in split] == [r["donor"] for r in rows[::4]]
    z, m, r = np.log(
        [
            [1 + float(a["redshift"]), float(a["stellar_in_half"]), float(a["radius"])]
            for a in rows
        ]
    ).T
    base = np.repeat(np.stack([z, z * z, z**3, m, r, m - 2 * r], 1), 3, axis=0)
    fold = np.repeat([int(s["fold"]) for s in split], 12)
    host = np.repeat([s["sid"] for s in split], 12)
    y = np.tile(np.repeat(np.arange(4), 3), len(split))
    mu = np.repeat([float(a["mu"]) for a in rows], 3)
    assert all(set(host[fold == k]).isdisjoint(host[fold != k]) for k in range(5))
    return base, fold, y, mu


def init(kind):
    global grid, masks, features, base, fold, y, mu, mode
    base, fold, y, mu = inputs()
    mode = kind
    if mode == "cnn":
        a = np.load(DATA / "maps.npz")
        grid, masks = a["images"], a["mask"]
    else:
        features = np.load(GRID / "grid.npz")["features"].reshape(len(y), 5, 5, 35)


def tree(x, tr, y, seed, time_only=False):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    def models():
        return [
            RandomForestClassifier(
                n_estimators=120, min_samples_leaf=7, n_jobs=1, random_state=seed
            ),
            XGBClassifier(
                n_estimators=65,
                max_depth=3,
                learning_rate=0.08,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=1,
                random_state=seed,
            ),
        ]

    result = []
    for k in range(2):
        p = models()[k].fit(x[tr], y[tr]).predict_proba(x[~tr])
        if time_only:
            result.append(p)
            continue
        qs = []
        for threshold in [0.25, 0.5]:
            cls = mu >= threshold
            weight = np.where(cls[tr], 0.5 / cls[tr].mean(), 0.5 / (~cls[tr]).mean())
            qs.append(
                models()[k]
                .fit(x[tr], cls[tr].astype(int), sample_weight=weight)
                .predict_proba(x[~tr])[:, 1]
            )
        result.append(np.column_stack([p, *qs]))
    return np.array(result)


def neural(x, tr, seed, images=None):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train = torch.tensor(np.flatnonzero(tr))
    test = torch.tensor(np.flatnonzero(~tr))
    tab = torch.tensor(
        ((x - x[tr].mean(0)) / x[tr].std(0).clip(1e-6)).clip(-5, 5), dtype=torch.float32
    )
    target = torch.tensor(y)
    ratio = torch.tensor(mu, dtype=torch.float32)
    if images is not None:
        valid = masks[:, None]
        mean = images[tr].sum((0, 2, 3), keepdims=True) / valid[tr].sum()
        sd = np.sqrt(
            (((images[tr] - mean) * valid[tr]) ** 2).sum((0, 2, 3), keepdims=True)
            / valid[tr].sum()
        )
        im = torch.tensor(
            np.concatenate([((images - mean) / sd).clip(-5, 5) * valid, valid], 1),
            dtype=torch.float32,
        )
        conv = nn.Sequential(
            nn.Conv2d(6, 12, 3, stride=2, padding=1),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )
        net = nn.Sequential(
            nn.Linear(96 + x.shape[1], 48), nn.SiLU(), nn.Dropout(0.2), nn.Linear(48, 6)
        )
        params = list(net.parameters()) + list(conv.parameters())
        epochs = 16
    else:
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 16),
        )
        params = net.parameters()
        epochs = 30
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.02)
    binary = (ratio[:, None] >= torch.tensor([0.25, 0.5])).float()
    freq = binary[train].mean(0)
    for _ in range(epochs):
        for ix in train[torch.randperm(len(train))].split(128):
            a = tab[ix]
            if images is not None:
                batch = torch.rot90(im[ix], int(torch.randint(4, (1,))), [2, 3])
                if torch.rand(()) < 0.5:
                    batch = batch.flip(3)
                a = torch.cat([a, conv(batch)], 1)
            out = net(a)
            loss = F.cross_entropy(out[:, :4], target[ix])
            if images is not None:
                w = torch.where(binary[ix] > 0, 0.5 / freq, 0.5 / (1 - freq))
                loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                    out[:, 4:], binary[ix], weight=w
                )
            else:
                loc, logscale, skew = (
                    out[:, 4:].reshape(-1, 4, 3)[torch.arange(len(ix)), target[ix]].T
                )
                ls = logscale.clamp(-2, 2)
                u = (torch.logit(ratio[ix]) - loc) * torch.exp(-ls)
                v = torch.asinh(u) + 0.8 * torch.tanh(skew)
                # Logit Jacobian depends only on the fixed training targets.
                loss = (
                    loss
                    + (
                        0.5 * torch.sinh(v) ** 2
                        + ls
                        + 0.5 * torch.log1p(u * u)
                        - torch.log(torch.cosh(v))
                    ).mean()
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 5)
            opt.step()
    net.eval()
    with torch.no_grad():
        if images is not None:
            conv.eval()
            raw = torch.stack(
                [
                    net(
                        torch.cat(
                            [tab[test], conv(torch.rot90(im[test], k, [2, 3]))], 1
                        )
                    )
                    for k in range(4)
                ]
            )
            return (
                torch.cat([raw[:, :, :4].softmax(-1), raw[:, :, 4:].sigmoid()], 2)
                .mean(0)
                .numpy()
            )
        out = net(tab[test])
        return torch.cat([out[:, :4].softmax(1), out[:, 4:]], 1).numpy()


def run(cell):
    i, j = cell
    result = np.zeros(
        (2 if mode == "tree" else 1, len(y), 16 if mode == "flow" else 6), dtype="f4"
    )
    if mode == "cnn":
        x = base
        images = grid[:, i] + ERROR[j] * grid[:, 5]
    else:
        x = np.c_[base, features[:, i, j]]
    for k in range(5):
        tr = fold != k
        seed = 4690 + k
        if mode == "tree":
            out = tree(x, tr, y, seed)
        else:
            out = neural(x, tr, seed, images if mode == "cnn" else None)
        result[:, ~tr] = out
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[:, :, :4].sum(-1), 1, atol=1e-5)
    return result


if __name__ == "__main__":
    kind = sys.argv[1]
    assert kind in ["tree", "cnn", "flow"]
    with ProcessPoolExecutor(
        int(sys.argv[2]), initializer=init, initargs=(kind,)
    ) as pool:
        vals = []
        for i, res in enumerate(pool.map(run, np.ndindex(5, 5))):
            vals.append(res)
            print(kind, i, flush=True)
    np.savez_compressed(
        DATA / f"{kind}.npz", pred=np.array(vals).reshape(5, 5, *vals[0].shape)
    )
