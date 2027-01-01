import unittest

import numpy as np
from memory_bits import conditional
from memory_events import peak
from memory_stats import fit, holm


class MemoryTests(unittest.TestCase):
    def test_origin_information(self):
        counts = np.zeros((3, 2, 32))
        counts[0, :, 0] = 1
        counts[1, 0, 0] = counts[1, 1, 1] = 1
        counts[2, 0, 0] = counts[2, 1, 4] = 1
        np.testing.assert_allclose(conditional(counts), [0, 1, 0])

    def test_sync(self):
        args = (2, {2: 1, 1: -1}, {1: 10, 2: 5}, {1: 20, 2: 22})
        self.assertEqual(peak(*args, {20: 4, 22: 100}), (20, 10, 4, 0.4))
        self.assertTrue(np.isnan(peak(*args, {22: 100})[-1]))

    def test_inference(self):
        np.testing.assert_allclose(holm([0.3, 0.01, 0.02]), [0.3, 0.03, 0.04])
        x = np.c_[np.ones(10), np.arange(10)]
        b, cov, df = fit(x, x @ np.array([2.0, 3.0]), np.arange(10) // 2)
        np.testing.assert_allclose(b, [2, 3])
        self.assertEqual(df, 4)
        np.testing.assert_allclose(cov, 0, atol=1e-18)
