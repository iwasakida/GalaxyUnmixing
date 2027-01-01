import unittest

import numpy as np
import pandas as pd
from labelswap_calibrate import DATA, FEATURES, OUT, classify, design
from labelswap_eval import summary


class Swap(unittest.TestCase):
    def test_ambiguity(self):
        p = np.zeros((5, 6))
        p[:, 2] = [0.2, 0.5, 0.6, 0.7, 0.7]
        p[:, 3] = [0, 0, 0, 0.8, 0.7]
        np.testing.assert_allclose(classify(p), [0, np.nan, 1, np.nan, np.nan])

    def test_terms(self):
        self.assertEqual(
            design(pd.DataFrame(np.ones((5, 7)), columns=FEATURES)).shape, (5, 29)
        )

    def test_pair(self):
        q = pd.DataFrame(
            {
                "sid": np.repeat(np.arange(8), 3),
                "fitmean": np.repeat([0.2, 0.1] * 4, 3),
                "mu2": np.repeat([0.3, 0.1] * 4, 3),
                "mu1": 0,
                "image": np.repeat([0, 1] * 4, 3),
            }
        )
        r = summary(q, "image", "main", "median")[0]
        self.assertEqual(r["hosts"], 8)
        np.testing.assert_allclose(
            [r["tree_value"], r["value"], r["diff_value"]], [10, -10, -20]
        )

    @unittest.skipUnless((OUT / "comparison.csv").exists(), "restore Step 23")
    def test_calibration(self):
        a = pd.read_csv(OUT / "accuracy.csv")
        self.assertLess(a.ld_max.max(), 0.001)
        t = pd.read_csv(OUT / "real.csv", dtype={"objid": str})
        self.assertEqual(t.objid.nunique(), 1075)
        self.assertGreater(
            (t.major_post.fillna(-1) == t["median"].fillna(-1)).mean(), 0.95
        )
        x = pd.read_csv(OUT / "predictions.csv").query("case=='main'")
        self.assertEqual(len(x), 1260)
        self.assertEqual(x.groupby("sid").fitmean.nunique().max(), 1)
        self.assertEqual(len(list(DATA.glob("r_*.npz"))), 420)
