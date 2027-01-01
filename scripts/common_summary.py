"""Collapse orthogonal views before resampling independent galaxy pairs."""

import numpy as np
import pandas as pd
from common_fetch import RES, ROOT, SAVE, plan
from spec_compare import interval, weights


def contrasts(d):
    assert (
        len(d) == 36
        and not d.duplicated(["kind", "view", "degree", "ages", "ring"]).any()
    )
    x = d.groupby(["kind", "degree", "ages", "ring"])[
        ["age", "Z", "light", "raw", "grid", "dn", "rms"]
    ].mean()
    core = x.xs(0, level="ring")
    out = x.xs(1, level="ring")
    z = core - out
    vals = {}
    for kind, degree, ages in core.index:
        tag = kind + str(ages) + "p" + str(degree)
        for col in ["age", "Z", "light", "dn"]:
            vals[tag + "_" + col] = z.loc[(kind, degree, ages), col]
        for name, table in [("inner", core), ("outer", out)]:
            vals[tag + "_" + name] = table.loc[(kind, degree, ages), "age"]
            if degree == 6 and ages == 8:
                for key in ["light", "dn"]:
                    vals[tag + "_" + key + "_" + name] = table.loc[
                        (kind, degree, ages), key
                    ]
    vals["raw"] = z.loc[("clean", 6, 8), "raw"]
    vals["grid"] = z.loc[("clean", 6, 8), "grid"]
    return vals


def main():
    prev = (
        pd.read_csv(ROOT / "results/spectra/forward.csv")
        .query("mode=='sn20'")
        .groupby("sid")
        .age_contrast.mean()
    )
    rows = []
    sources = []
    for r in plan():
        pid = r["plateifu"]
        p = RES / (pid + ".csv")
        if not p.exists():
            continue
        d = pd.read_csv(p)
        assert d.sid.eq(r["sid"]).all() and d.plateifu.eq(pid).all()
        with np.load(SAVE / (pid + ".npz")) as a:
            pipe, mass, light, dust = a["pipe"][0] - a["pipe"][1]
            assert abs(pipe - r["age_contrast"]) < 1e-5
            sources.append(
                {
                    "plateifu": pid,
                    **{
                        k: a[k].item()
                        for k in ["url", "sha256", "nbytes", "quality", "ebv"]
                    },
                    "coverage_min": a["coverage"].mean(1).min(),
                    "max_rest": a["wave"][-1] / (1 + r["z"]),
                }
            )
        real = d.query("kind=='real' and degree==6 and ages==8")
        rows.append(
            {
                "plateifu": pid,
                "sid": r["sid"],
                "pipe": pipe,
                "mass": mass,
                "pipe_light": light,
                "dust": dust,
                "previous": prev.loc[r["sid"]],
                "min_status": d.status.min(),
                "boundary": bool(
                    (real.sigma < 16).any()
                    or (real.sigma > 429).any()
                    or (abs(real.vel) > 490).any()
                ),
                "rms": real.rms.max(),
                **contrasts(d),
            }
        )
    a = pd.DataFrame(rows)
    a["old_gap"] = a.previous - a["pipe"]
    a["pipe_weight_shift"] = a.mass - a["pipe"]
    a["aperture_shift"] = a.raw - a.previous
    a["real_shift"] = a.real8p6_age - a["pipe"]
    a["mock_shift"] = a.mock8p6_age - a.previous
    a["clean_bias"] = a.clean8p6_age - a.grid
    a["dense_clean_bias"] = a.clean24p6_age - a.grid
    a["noise_shift"] = a.mock8p6_age - a.clean8p6_age
    for mode in ["8p6", "8p0", "24p6"]:
        for k in ["age", "light", "dn", "Z", "inner", "outer"]:
            a["gap_" + mode + "_" + k] = (
                a["mock" + mode + "_" + k] - a["real" + mode + "_" + k]
            )
    for key in ["light_inner", "light_outer", "dn_inner", "dn_outer"]:
        a["gap_" + key] = a["mock8p6_" + key] - a["real8p6_" + key]
    a["gap_shift"] = a.gap_8p6_age - a.old_gap
    a["continuum_effect"] = a.gap_8p6_age - a.gap_8p0_age
    a["library_effect"] = a.gap_24p6_age - a.gap_8p6_age
    a["real_continuum"] = a.real8p6_age - a.real8p0_age
    np.testing.assert_allclose(a.gap_shift, a.mock_shift - a.real_shift, atol=1e-7)
    a.to_csv(RES / "pairs.csv", index=False)
    pd.DataFrame(sources).to_csv(RES / "sources.csv", index=False)
    summary = []
    for subset, df in [
        ("all", a),
        ("plate", a),
        ("drp_zero", a[pd.DataFrame(sources).quality == 0]),
        ("low_ebv", a[pd.DataFrame(sources).ebv < 0.05]),
        ("interior", a[~a.boundary]),
        ("low_residual", a[a.rms < 0.04]),
    ]:
        if not len(df):
            continue
        w = weights(len(df), np.random.default_rng(1703))
        if subset == "plate":
            ids, ix = np.unique(df.plateifu.str.split("-").str[0], return_inverse=True)
            w = weights(len(ids), np.random.default_rng(1704))[:, ix]
            w = w / w.sum(1, keepdims=True) * len(df)
        for key in df.columns[2:]:
            vals = df[key].to_numpy(dtype=float)
            assert np.isfinite(vals).all()
            summary.append(
                {
                    "subset": subset,
                    "n": len(df),
                    "field": key,
                    **interval(w @ vals / len(df)),
                    "median": np.median(vals),
                }
            )
    s = pd.DataFrame(summary)
    s.to_csv(RES / "summary.csv", index=False)
    print(
        s.query(
            "subset=='all' and field in ['old_gap','gap_8p6_age','gap_24p6_age','gap_shift','gap_8p0_age','clean_bias','noise_shift','real_shift','dense_clean_bias','gap_8p6_light','gap_8p6_dn']"
        )
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
