import unittest

import numpy as np
from detect_controls import pairs
from detect_cross import label
from detect_fit import auc, shapley
from sklearn.metrics import roc_auc_score


class Detection(unittest.TestCase):
    def test_padding(self):
        n = np.zeros((3, 15), int)
        m = np.zeros((3, 15, 2))
        n[1:, 2] = 1
        m[1:, 2, 0] = np.log10([0.3, 0.1])
        np.testing.assert_array_equal(label(n, m, 1, 5), [False, True, False])

    def test_auc(self):
        y = np.array([1, 0, 1, 0], bool)
        p = np.array(
            [[0.5, 0.3, 0.7], [0.8, 0.2, 0.1], [0.4, 0.2, 0.9], [0.3, 0.5, 0.1]]
        )
        weights = np.array([[1, 1, 1, 1], [1, 2, 3, 0]])
        for v, w in zip(auc(y, p, weights), weights):
            self.assertAlmostEqual(
                v, roc_auc_score(y.repeat(3), p.ravel(), sample_weight=w.repeat(3))
            )

    def test_synergy(self):
        u = np.array([s.bit_count() + 2 * ((s & 3) == 3) for s in range(32)])
        v = shapley(u)
        np.testing.assert_allclose(v[:6], [2, 2, 1, 1, 1, 2])
        np.testing.assert_allclose(v[6:], 0)

    def test_pairs(self):
        y = np.array([1, 0, 1, 0], bool)
        i, j = pairs(
            np.array([[0, 0], [0, 0.08], [0, 0.1], [0, 0.2]]),
            y,
            ~y,
            np.array([0, 0, 1, 0]),
        )
        np.testing.assert_array_equal(i, [0])
        np.testing.assert_array_equal(j, [1])
