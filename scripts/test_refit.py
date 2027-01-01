import unittest

import numpy as np
import pandas as pd
from refit_eval import DATA, OUT, ROOT, measures, weights
from sklearn.metrics import roc_auc_score


class Refit(unittest.TestCase):
    def test_auc(self):
        x = np.array([0, 0, 0.2, 0.5, 0.6])
        y = np.array([0, 1, 0, 1, 0])
        w = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 3, 2]])
        _, a, _, _ = measures(x, y, w)
        np.testing.assert_allclose(a, [roc_auc_score(y, x, sample_weight=v) for v in w])

    def test_group(self):
        w = weights(pd.DataFrame({"sid": [1, 1, 2]}), 12, True)
        np.testing.assert_allclose(w[:, 0], w[:, 1])
        np.testing.assert_allclose(w.sum(1), 2)

    def test_data(self):
        t = pd.read_csv(OUT / "observed.csv")
        self.assertEqual(t.mangaid.nunique(), 377)
        self.assertEqual(t.quality.sum(), 371)
        self.assertFalse(
            set(t.mangaid) & set(pd.read_csv(ROOT / "results/history/real.csv").mangaid)
        )
        for pid in t.plateifu:
            with np.load(DATA / f"fit_{pid}.npz") as f:
                normal = f["counts"] >= 800
                np.testing.assert_allclose(f["weights"][normal].sum(1), 1)
                self.assertTrue(np.isnan(f["weights"][~normal]).all())

    def test_paper(self):
        s = pd.read_csv(OUT / "summary.csv").set_index(["group", "label", "field"])
        t = pd.read_csv(OUT / "sim.csv").dropna(subset=["image"])
        self.assertEqual(t.sid.nunique(), 277)
        self.assertEqual(t.groupby("image").tree.sum().tolist(), [7, 69])
        for key, y in [("tree", t.tree), ("image", t.image)]:
            r = s.loc["selected", key, "ppxf"]
            self.assertAlmostEqual(
                r.value, 100 * (t.ppxf[y == 1].mean() - t.ppxf[y == 0].mean())
            )
            self.assertAlmostEqual(
                s.loc["selected", key, "score"].auc_value, roc_auc_score(y, t.score)
            )
        self.assertAlmostEqual(
            s.loc["selected", "image", "mix_only"].value,
            s.loc["selected", "tree", "ppxf"].value * (69 / 400 - 7 / 165),
        )
        self.assertAlmostEqual(
            s.loc["paired", "major_post", "ppxf-fixed"].value, -2.2074272268
        )

    def test_matching(self):
        t = pd.read_csv(OUT / "observed.csv").set_index("plateifu")
        p = pd.read_csv(OUT / "pairs_major_post.csv")
        self.assertEqual(len(set(p.left) | set(p.right)), 190)
        for k, tol in [("logM", 0.1), ("z", 0.01)]:
            self.assertLessEqual(
                abs(t.loc[p.left, k].values - t.loc[p.right, k].values).max(), tol
            )
