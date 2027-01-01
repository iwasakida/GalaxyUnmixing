import unittest

import numpy as np
from obs_measure import N, histogram, maps, transfer


class Observing(unittest.TestCase):
    def test_response(self):
        p = transfer(128, 63.5, 1, 2.1)
        np.testing.assert_allclose(p.sum(0), 1)
        np.testing.assert_allclose(p, p[::-1, ::-1], atol=1e-14)

    def test_beam(self):
        raw = np.array([[1, 1], [2, 4], [0.01, 0.01], [-50, 50], [2500, 2500]])
        out = maps(raw, np.ones(2, int), np.ones((5, 2)), np.ones((5, 2)))
        np.testing.assert_allclose(out[1, 4], 50)
        np.testing.assert_allclose(out[1, 3], 0)
        np.testing.assert_allclose(out[1, 1], np.log10(3))
        np.testing.assert_allclose(out[3] - out[1], 2 * (out[2] - out[1]))
        np.testing.assert_allclose(out[4], 1)

    def test_null_conserves_counts(self):
        rng = np.random.default_rng(1)
        h = histogram(
            rng.normal(size=(5, 64)),
            np.arange(64) // 8,
            np.ones(64),
            np.arange(64),
            np.ones(64),
            np.arange(64) % 2 == 0,
            rng,
        )
        self.assertEqual(h.shape, (4, 5, N + 1, 2, 8))
        np.testing.assert_allclose(h.sum(-1), 8)
