import unittest

import numpy as np
from scipy.optimize import nnls
from track_fit import TAUS, fit, half


class TestTrack(unittest.TestCase):
    def test_profile(self):
        t = np.array([0.0, 0.16, 0.31, 0.6, 1, 1.5, 2, 3, 4])
        ys = np.array(
            [
                0.07 * np.exp(-t / 0.65) + 0.012,
                0.02 + t * 0.01,
                np.exp(-t / 0.07) - 0.05,
            ]
        )
        tau, a, b, rmse = fit(t, ys)
        self.assertTrue(np.isnan(tau[1]))
        self.assertAlmostEqual(tau[0], 0.65, delta=0.006)
        self.assertTrue(np.all((a >= 0) & (b >= 0)))
        for y, e in zip(ys, rmse):
            self.assertAlmostEqual(
                e,
                min(nnls(np.c_[np.exp(-t / g), np.ones_like(t)], y)[1] for g in TAUS)
                / np.sqrt(len(t)),
                places=7,
            )

    def test_half(self):
        self.assertEqual(half([0, 0.5, 1], np.array([4.0, 3.0, 1.0])), 0.75)
        self.assertTrue(np.isnan(half([0, 1], np.array([4.0, 3.0]))))
