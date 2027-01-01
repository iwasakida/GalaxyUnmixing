import unittest

import numpy as np
from dyn_models import MODELS, fit, solve
from dyn_radial import histogram
from dyn_time import tdyn
from scipy.optimize import nnls


class DynamicsTests(unittest.TestCase):
    def test_tdyn(self):
        self.assertAlmostEqual(tdyn(1, 1e10), 0.00471483, places=5)
        self.assertAlmostEqual(tdyn(4, 4) / tdyn(1, 1), 4)

    def test_nonnegative_grid(self):
        rng = np.random.default_rng(46)
        x = rng.random((17, 9, 3))
        y = rng.normal(size=(9, 5))
        _, beta, mse = solve(y, x)
        self.assertTrue(np.all(beta >= 0))
        for i in range(5):
            self.assertAlmostEqual(mse[i], min(nnls(z, y[:, i])[1] ** 2 for z in x))

    def test_missing_future(self):
        x = np.tile(np.arange(11, dtype=float), (5, 1))
        x[0, 9:] = np.nan
        y = np.tile(np.exp(-x[:, :9, None]), (1, 1, 5))
        train = np.arange(5) != 4
        for _, _, p in fit(x, y, train, ~train, "elapsed", MODELS):
            self.assertTrue(np.isfinite(p).all())
            self.assertEqual(p.shape, (1, 11))

    def test_shuffles(self):
        rng = np.random.default_rng(42)
        loc = rng.integers(4096, size=1000)
        h, n = histogram(
            rng.random((5, 64, 64)), loc, np.ones(len(loc)), rng.random(1000) > 0.5, rng
        )
        self.assertEqual(n.sum(), len(loc))
        np.testing.assert_allclose(h.sum(-1), np.broadcast_to(n, h.shape[:-1]))


if __name__ == "__main__":
    unittest.main()
