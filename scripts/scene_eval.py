"""Paired contrasts across imaging and SFH pipelines, clustered by galaxy."""

import numpy as np
import pandas as pd
from history_fit import window
from labelswap_calibrate import FEATURES, OUT, ROOT, STAGES, classify, design
from labelswap_eval import interval
from scipy.special import expit

DEST = ROOT / "results/scene"
DATA = ROOT / "data/scene"
KEY = ["sid", "view"]
CASES = ["base", "near", "dust", "both"]


def predict(t):
    c = pd.read_csv(OUT / "coeff.csv")
    return classify(expit(design(t) @ c[["median_" + k for k in STAGES]].values))


def real():
    def read(p):
        return pd.read_csv(ROOT / p, dtype={"objid": str})

    t = (
        read("results/history/real.csv")
        .query("quality")[["plateifu", "fitmean", "altmean"]]
        .merge(
            read("results/external/labels.csv").query("sep_sdss<=2")[
                ["plateifu", "objid", "major_post"]
            ],
            validate="1:1",
        )
        .merge(read("data/labelswap/ref.csv"), on="objid", validate="1:1")
    )
    assert len(t) == 111 and not t[["low", "segmap", "outlier"]].values.any()
    t["image"] = predict(t)
    return t.rename(
        columns={
            "plateifu": "sid",
            "fitmean": "ppxf",
            "altmean": "firefly",
            "major_post": "catalog",
        }
    )


def sim(with_fit=True):
    base = pd.read_csv(OUT / "main.csv").set_index(KEY).sort_index()
    changed = pd.read_csv(DEST / "changed.csv").set_index(KEY)
    inp = pd.read_csv(DATA / "inputs.csv").set_index(KEY).sort_index()
    assert inp.index.equals(base.index) and len(base) == 1260
    b = pd.read_csv(OUT / "bounds.csv", index_col=0)
    frames = {}
    for name in CASES:
        f = base.copy() if name != "both" else frames["dust"][base.columns].copy()
        sub = changed[changed.case == name]
        if name != "base":
            assert sub.index.is_unique and sub.index.sort_values().equals(
                inp.index if name == "dust" else inp.index[inp["count"] > 0]
            )
            f = pd.concat([f.drop(sub.index), sub[f.columns]]).sort_index()
        f["good"] = (
            (f.edge == 0)
            & (f.sn >= 2.5)
            & (f[FEATURES] >= b.loc[0, FEATURES]).all(axis=1)
            & (f[FEATURES] <= b.loc[1, FEATURES]).all(axis=1)
        )
        f["image"] = np.where(f.good, predict(f), np.nan)
        frames[name] = f
    t = pd.concat(frames, names=["case"]).reset_index()
    t["common"] = t.groupby(KEY).good.transform("all")
    host = pd.read_csv(ROOT / "data/reversal/sim.csv")[
        ["sid", "fitmean", "mu2"]
    ].rename(columns={"fitmean": "relative"})
    spec = (
        pd.read_csv(ROOT / "results/history/mock.csv")[
            KEY + ["fitmean", "altmean", "template"]
        ]
        .rename(columns={"fitmean": "ppxf", "altmean": "particle"})
        .sort_values(KEY)
    )
    if with_fit:
        values = []
        for sid, g in spec.groupby("sid"):
            with np.load(DATA / f"spectral/fit_{sid}.npz") as f:
                assert (g.template == str(f["template"])).all() and np.allclose(
                    f["mock"].sum(-1), 1
                )
                values.extend(f["mock"][..., window(f["ages"])].sum(-1).mean(1))
        spec["screen"] = values
    return t.merge(host, on="sid", validate="m:1").merge(spec, on=KEY, validate="m:1")


class Bootstrap:
    def __init__(self, t, seed):
        ids, self.idx = np.unique(t.sid, return_inverse=True)
        n = len(ids)
        self.w = np.vstack(
            [
                np.ones(n),
                np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 4000),
            ]
        )

    def contrast(self, x, y):
        def mean(k):
            m = y == k
            d = self.w @ np.bincount(self.idx, m.astype(float))
            n = self.w @ np.bincount(self.idx, m * x * 100)
            return np.divide(n, d, out=np.full(len(n), np.nan), where=d > 0)

        assert np.isfinite(x).all()
        return mean(1) - mean(0)


def evaluate(t, r):
    rows = []
    diffs = []
    sw = []

    def compare(scope, key, a, b):
        diffs.append(dict(scope=scope, comparison=key, **interval(a - b)))

    def calc(bs, scope, name, f, col, y):
        v = bs.contrast(f[col].values, np.asarray(y))
        rows.append(
            dict(
                scope=scope,
                case=name,
                sfh=col,
                pos=sum(y == 1),
                neg=sum(y == 0),
                hosts=f.loc[np.isfinite(y), "sid"].nunique(),
                **interval(v),
            )
        )
        return v

    br = Bootstrap(r, 2401)
    ref = {}
    for key in ["image", "catalog"]:
        for col in ["firefly", "ppxf"]:
            ref[key, col] = calc(br, "real", key, r, col, r[key])
        compare("real", key + " ppxf-firefly", ref[key, "ppxf"], ref[key, "firefly"])
    base = t.query("case=='base'").sort_values(KEY)
    bs = Bootstrap(base, 2402)
    for scope in ["all", "common"]:
        v = {}
        for case in CASES:
            f = t[t.case == case].sort_values(KEY)
            assert np.array_equal(f[KEY], base[KEY])
            use = f.good if scope == "all" else f.common
            y = f.image.where(use)
            label = np.where(use, y.fillna(2), 3)
            if case == "base":
                old = label
            sw.append(
                {
                    "scope": scope,
                    "case": case,
                    "good": sum(use),
                    "changed": sum(old != label),
                    "direct": sum(old + label == 1),
                    "excluded": sum(label == 2),
                }
            )
            for col in ["relative", "particle", "ppxf", "screen"]:
                if col not in f:
                    continue
                a = v[case, col] = calc(bs, scope, case, f, col, y)
                tree = np.where(y.isna(), np.nan, (f.mu2 >= 0.25).astype(float))
                h = calc(bs, scope, case + "_tree", f, col, tree)
                compare(scope, case + " image-tree " + col, a, h)
                compare(scope, case + "-base " + col, a, v["base", col])
            compare(
                scope, case + " ppxf-particle", v[case, "ppxf"], v[case, "particle"]
            )
            if "screen" in f:
                compare(
                    scope, case + " screen-ppxf", v[case, "screen"], v[case, "ppxf"]
                )
        for col in ["relative", "particle", "ppxf", "screen"]:
            if ("both", col) in v:
                compare(
                    scope,
                    "interaction " + col,
                    v["both", col] - v["near", col],
                    v["dust", col] - v["base", col],
                )
        if "screen" in t:
            compare(
                scope, "both screen-base ppxf", v["both", "screen"], v["base", "ppxf"]
            )
            compare(scope, "TNG-MaNGA", v["both", "screen"], ref["image", "ppxf"])
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(sw)


if __name__ == "__main__":
    t = sim()
    r = real()
    for name, x in zip(
        ["summary", "contrasts", "switches", "projections", "observed"],
        [*evaluate(t, r), t, r],
    ):
        x.to_csv(DEST / f"{name}.csv", index=False)
