import unittest

import numpy as np
from cap_eval import cdf, quantile
from cap_recal import thresholds


class Capacity(unittest.TestCase):
    def test_mixture(self):
        p = np.zeros((3, 16))
        p[:, :4] = 0.25
        np.testing.assert_allclose(cdf(p, 0.5), 0.5)
        p[:, 4:] = np.random.default_rng(468).normal(size=(3, 12)) * 0.4
        for level in [0.05, 0.5, 0.95]:
            m = quantile(p, level)
            np.testing.assert_allclose(cdf(p, m), level, atol=1e-5)

    def test_monotone(self):
        p = np.zeros((10, 16))
        p[:, :4] = [0.1, 0.3, 0.4, 0.2]
        p[:, 4:] = np.arange(12) * 0.03
        self.assertTrue((np.diff(cdf(p, np.linspace(0.01, 0.99, 10))) > 0).all())

    def test_calibration_excludes_outer(self):
        fold = np.arange(25) % 5
        pit = np.full((5, 25), 0.75)
        pit[np.arange(5)[:, None] == fold] = np.nan
        np.testing.assert_allclose(thresholds(pit, fold, 0.9), 0.25)
