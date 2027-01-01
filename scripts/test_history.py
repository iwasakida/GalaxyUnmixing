import unittest

import numpy as np
import pandas as pd
from history_fetch import OUT
from history_fit import window
from history_match import cluster


class History(unittest.TestCase):
    def test_window(self):
        self.assertEqual(
            window(np.array([0.99, 1, 2, 3, 3.01])).tolist(),
            [False, True, True, True, False],
        )

    def test_reuse(self):
        w, n = cluster([[1, 2], [2, 3], [4, 5]])
        self.assertEqual(n, 2)
        np.testing.assert_allclose(w[:, 0], w[:, 1])
        np.testing.assert_allclose(w.sum(1), 1)

    @unittest.skipUnless((OUT / "assignments.csv").exists(), "restore Step 19")
    def test_matched(self):
        x = pd.read_csv(OUT / "mock.csv").groupby("sid").mean(numeric_only=True)
        z = pd.read_csv(OUT / "real.csv").set_index("plateifu")
        for (g, k, t), q in pd.read_csv(OUT / "assignments.csv").groupby(
            ["group", "proxy", "tol"]
        ):
            a = q.pivot(index="plateifu", columns="stage", values="sid")
            self.assertFalse(a.isna().any().any())
            self.assertTrue(all(a.nunique() == len(a)))
            key = "alt" if k == "alt" else "fit"
            for col, scale in [
                ("density_contrast", 0.1),
                ("logM", 0.1),
                (key + "0", t),
                (key + "1", t),
            ] + ([("fitgrad", t)] if k == "strict" else []):
                self.assertLessEqual(
                    abs(
                        x.loc[a.spatial, col].values - z.loc[a.index, col].values
                    ).max(),
                    scale + 1e-9,
                )

    @unittest.skipUnless((OUT / "pair_ids.csv").exists(), "restore Step 19")
    def test_pairs(self):
        for _, q in pd.read_csv(OUT / "pair_ids.csv").groupby(["proxy", "activity"]):
            self.assertEqual(len(set(q.positive) | set(q.negative)), 2 * len(q))
