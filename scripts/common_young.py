"""Post-hoc diagnostics of the relative contribution of young stellar populations."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from common_fetch import RES, SAVE, plan
from common_fit import GOOD, C, W, fit, mock, vac_to_air
from scipy.stats import spearmanr
from spec_compare import interval, weights


def measure(r):
    pid = r["plateifu"]
    p = RES / ("young_" + pid.replace("-", "_") + ".csv")
    if p.exists():
        return
    with np.load(SAVE / (pid + ".npz")) as data:
        wave = vac_to_air(data["wave"] / (1 + r["z"]))
        y = np.array([np.interp(W, wave, x) for x in data["flux"]])
        mask = np.array([np.interp(W, wave, c) > 0.98 for c in data["coverage"]])
    sims = mock(r)
    out = []
    for k in [0, 1]:
        ok = mask[k] & GOOD & np.isfinite(y[k]) & (y[k] > 0)
        real = y[k] / np.median(y[k, ok])
        noise = np.median(abs(np.diff(real, 2)[ok[1:-1]])) / 0.67449 / np.sqrt(6)
        rng = np.random.default_rng([1702, r["sid"], k])
        for v, signal in enumerate(
            [real] + [rings[k][0] + noise * rng.normal(size=len(W)) for rings in sims]
        ):
            pp, norm, labels, mass = fit(signal, ok, 6, details=True)
            young = labels[:, 0] < 0
            components = {}
            for weight, arr in [
                ("mass", mass),
                ("light", pp.weights / pp.weights.sum()),
            ]:
                for threshold in [1, 3]:
                    components[f"{weight}_lt{threshold}"] = arr @ np.minimum(
                        labels[:, 0] - np.log10(threshold), 0.0
                    )
            u = W / np.exp(pp.sol[0] / C)
            hb = abs(u - 4861.33) < 8
            side = (abs(u - 4861.33) > 14) & (abs(u - 4861.33) < 30)
            residual = (norm - pp.bestfit) / pp.bestfit.clip(0.1)
            ew = np.sum((residual[hb] - np.median(residual[side])) * np.gradient(u)[hb])
            out.append(
                {
                    "plateifu": pid,
                    "ring": k,
                    "view": v - 1,
                    "young_mass": mass[young].sum(),
                    "young_light": pp.weights[young].sum() / pp.weights.sum(),
                    "Hb": ew if mask[k, hb].all() else np.nan,
                    "age": mass @ labels[:, 0],
                    **components,
                }
            )
    pd.DataFrame(out).to_csv(p, index=False)


def summarize():
    d = pd.read_csv(RES / "pairs.csv")
    rows = []
    for r in d.itertuples():
        q = pd.read_csv(RES / ("young_" + r.plateifu.replace("-", "_") + ".csv"))
        assert len(q) == 8
        row = {"plateifu": r.plateifu}
        for tag, part in [("real", q[q.view < 0]), ("mock", q[q.view >= 0])]:
            t = part.groupby("ring").mean(numeric_only=True)
            np.testing.assert_allclose(
                t.age.iloc[0] - t.age.iloc[1], getattr(r, tag + "8p6_age"), atol=1e-6
            )
            for comp in ["mass_lt1", "mass_lt3", "light_lt1", "light_lt3"]:
                row[tag + "_" + comp] = t.loc[0, comp] - t.loc[1, comp]
            for k in ["young_light", "young_mass", "Hb"]:
                row[tag + "_" + k + "_inner"] = t.loc[0, k]
                row[tag + "_" + k + "_outer"] = t.loc[1, k]
                row[tag + "_" + k] = t.loc[1, k] - t.loc[0, k]
        for k in ["young_light", "young_mass"]:
            row["diff_" + k] = row["real_" + k] - row["mock_" + k]
        for comp in ["mass_lt1", "mass_lt3", "light_lt1", "light_lt3"]:
            row["gap_" + comp] = row["mock_" + comp] - row["real_" + comp]
            row["remaining_" + comp] = (
                r.gap_8p6_age if comp.startswith("mass") else r.gap_8p6_light
            ) - row["gap_" + comp]
        rows.append(row)
    x = pd.DataFrame(rows).set_index("plateifu")
    x.to_csv(RES / "young_pairs.csv")
    results = []
    for col in x:
        values = x[col].dropna().to_numpy()
        w = weights(len(values), np.random.default_rng(1703))
        results.append(
            {"metric": col, "n": len(values), **interval(w @ values / len(values))}
        )
    pd.DataFrame(results).to_csv(RES / "young_summary.csv", index=False)
    valid = x.real_Hb.notna().to_numpy()
    groups = []
    effects = {}
    group_rng = np.random.default_rng(1707)
    for label, keep in [
        ("outer_stronger", x.real_Hb > 0),
        ("inner_stronger", x.real_Hb <= 0),
    ]:
        df = d.loc[keep.to_numpy()]
        w = weights(len(df), group_rng)
        for key in [
            "gap_8p6_age",
            "gap_8p6_light",
            "gap_8p6_dn",
            "real8p6_light",
            "mock8p6_light",
        ]:
            effect = w @ df[key].to_numpy() / len(df)
            effects.setdefault(key, []).append(effect)
            groups.append(
                {
                    "group": label,
                    "field": key,
                    "n": len(df),
                    **interval(effect),
                }
            )
    for key, (high, low) in effects.items():
        groups.append(
            {
                "group": "outer_minus_inner",
                "field": key,
                "n": valid.sum(),
                **interval(high - low),
            }
        )
    pd.DataFrame(groups).to_csv(RES / "hb_groups.csv", index=False)
    hb = x.real_Hb.to_numpy()[valid]
    rng = np.random.default_rng(1705)
    idx = rng.integers(len(hb), size=(3000, len(hb)))
    from scipy.stats import rankdata

    def centered_rank(v):
        a = rankdata(v[idx], axis=1)
        a -= a.mean(1, keepdims=True)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    pairs = []
    for key in [
        "real8p6_age",
        "real8p6_light",
        "real8p6_dn",
        "gap_8p6_age",
        "gap_8p6_light",
    ]:
        v = d[key].to_numpy()[valid]
        draws = (centered_rank(v) * centered_rank(hb)).sum(1)
        pairs.append(
            {
                "field": key,
                "n": len(v),
                **interval(np.r_[spearmanr(v, hb).statistic, draws]),
            }
        )
    pd.DataFrame(pairs).to_csv(RES / "hb.csv", index=False)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(
            pool.map(
                measure,
                [r for r in plan() if (RES / (r["plateifu"] + ".csv")).exists()],
            )
        )
    summarize()
