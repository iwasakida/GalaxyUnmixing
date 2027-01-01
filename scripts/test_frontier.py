import unittest

import numpy as np
from frontier_fit import folds, scores
from frontier_grid import features, kernel
from frontier_limits import band


class FrontierTests(unittest.TestCase):
    def test_fold(self):
        a = folds(np.repeat(np.arange(11), 2))
        np.testing.assert_array_equal(a[::2], a[1::2])

    def test_kernel(self):
        p = kernel(72, 36, 2)
        np.testing.assert_allclose(p[:, 75:115].sum(0), 1, atol=1e-10)

    def test_constant(self):
        x = np.arange(-3, 4)
        a = features(np.ones((5, 5, 7)), x, x * 0)
        np.testing.assert_allclose(a[..., 1:], 0)

    def test_perfect(self):
        p = np.repeat(np.eye(4)[None, :, None, :], 3, axis=2)
        values = scores(p, np.array([[0, 1, 2, 4]]))
        for k, v in values.items():
            np.testing.assert_allclose(v, 0 if k in ["bits", "mae"] else 1)

    def test_band(self):
        rng = np.random.default_rng(45)
        g = rng.normal(size=(5, 5, 20))
        w = rng.multinomial(20, [0.05] * 20, size=1000) / 20
        a, lo, hi = band(g, w).transpose(2, 0, 1)
        self.assertTrue(np.all((lo < a) & (hi > a)))
