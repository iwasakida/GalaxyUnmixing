import unittest

import numpy as np
from curve_eval import intervals, subsets


class CurveTests(unittest.TestCase):
    def test_nested(self):
        y = np.arange(163) % 3 == 0
        last = {}
        for seed, idx in subsets(y):
            self.assertEqual(len(set(idx)), len(idx))
            self.assertTrue(last.get(seed, set()) <= set(idx))
            self.assertLessEqual(abs(y[idx].sum() - len(idx) * y.mean()), 0.50001)
            last[seed] = set(idx)
        self.assertEqual(len(last), 101)
        self.assertEqual(len(last[0]), len(y))

    def test_average_losses(self):
        y = np.array([0.0, 1.0])
        scores = {
            key: [y]
            for key in ["full", "old25", "control", "radial", "control25", "radial25"]
        }
        scores["draw25"] = [y, 1 - y]
        contrast = intervals(y, scores)[0]
        for k in ["gain", "low", "high"]:
            self.assertAlmostEqual(contrast[k], 0.5)
