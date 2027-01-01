import unittest

import numpy as np
import pandas as pd
from reversal_balance import normalized_weights
from reversal_data import DATA, OUT, fractions


class Reversal(unittest.TestCase):
    def test_fraction(self):
        a = np.zeros((2, 8, 3))
        a[0, :3, 0] = np.log10([1, 3, 4])
        a[0, :3, 2] = [0.2, 0.3, 0.5]
        np.testing.assert_allclose(fractions(a), [0.5, np.nan])

    def test_weights(self):
        a = np.array([[1, 1], [1, 2], [1, 1], [1, 2]])
        w = normalized_weights(a, np.array([True, True, False, False]), np.ones((1, 4)))
        np.testing.assert_allclose(w, [[0.5, 0.5, -0.5, -0.5]])

    @unittest.skipUnless((OUT / "decomposition.csv").exists(), "restore Step 22")
    def test_samples(self):
        a = pd.read_csv(DATA / "scale.csv")
        self.assertEqual(a.plateifu.nunique(), 377)
        np.testing.assert_allclose(a.relative, a.fitmean)
        self.assertTrue(a.fixed.notna().all())
        q = pd.read_csv(OUT / "decomposition.csv").pivot(
            index="sample", columns="component", values="value"
        )
        np.testing.assert_allclose(q.positive - q.negative, q.gap)
        w = pd.read_csv(OUT / "influence.csv")
        np.testing.assert_allclose(w.groupby("major_post").signed_weight.sum(), [-1, 1])
