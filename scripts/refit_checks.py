"""Stress tests for the shared spectral feature and the simulation classifier."""

import pandas as pd
from grad_rank import model
from refit_eval import OUT, ROOT, interval, measures, predict, simulated, weights
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def run():
    t = simulated()
    predict(t)
    f = t.dropna(subset=["image"]).copy()
    assert len(f) == 565
    rows = []
    for split, groups in [("host", t.fof), ("template", t.template)]:
        for seed in range(2610, 2630):
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            for tr, te in folds.split(t, t.tree, groups):
                assert not set(t.fof.iloc[tr]) & set(t.fof.iloc[te])
                for col, features in [
                    ("both", ["ppxf", "gradient"]),
                    ("mean", ["ppxf"]),
                ]:
                    x = t[features].values
                    t.loc[te, col] = (
                        model("XGB")
                        .fit(x[tr], t.tree.iloc[tr])
                        .predict_proba(x[te])[:, 1]
                    )
            g = t.dropna(subset=["image"])
            for name, s, label in [
                ("full", t, "tree"),
                ("tree", g, "tree"),
                ("image", g, "image"),
            ]:
                rows.append(
                    {
                        "split": split,
                        "seed": seed,
                        "target": name,
                        "mean_auc": roc_auc_score(s[label], s["mean"]),
                        "both_auc": roc_auc_score(s[label], s.both),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "splits.csv", index=False)
    rows = []
    source = (
        pd.read_csv(ROOT / "results/detection/galaxies.csv").set_index("sid").source
    )
    for key, b in [
        ("joint", f),
        ("one_view", f.sort_values("view").drop_duplicates("sid")),
        ("size_pool", f[f.sid.map(source) == "size"]),
    ]:
        w = weights(b, 2602)
        if key == "joint":
            # Crossed resampling over the simulated host and the observational template.
            w *= weights(b.assign(sid=b.template), 2603)
        for score in ["score", "ppxf"]:
            a = measures(b[score], b.image, w)
            h = measures(b[score], b.tree, w)
            for k, x in [
                ("image", a),
                ("tree", h),
                ("image-tree", [j - l for j, l in zip(a, h)]),
            ]:
                rows.append(
                    dict(
                        sample=key,
                        hosts=b.sid.nunique(),
                        templates=b.template.nunique(),
                        views=len(b),
                        field=score,
                        label=k,
                        **interval(x[0]),
                        **{"auc_" + name: v for name, v in interval(x[1]).items()},
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False)


if __name__ == "__main__":
    run()
