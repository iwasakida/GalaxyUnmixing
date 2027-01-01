import unittest

import numpy as np
from size_features import match, predict, spatial


class SizeTests(unittest.TestCase):
    def test_rotation_scale(self):
        a = np.random.default_rng(46).random((64, 64))
        np.testing.assert_allclose(spatial(a), spatial(np.rot90(a * 13)), atol=1e-12)
        self.assertAlmostEqual(spatial(a)[:8].sum(), 1.0)

    def test_match(self):
        data = np.array(
            [
                [1, 0, 10, 9, 0.4],
                [2, 0, 10, 9, 0.45],
                [3, 1, 10, 9, 0.42],
                [4, 1, 10, 9, 0.35],
                [5, 1, 10, 9, 0.6],
            ]
        )
        self.assertEqual(set(map(tuple, match(data))), {(0, 3), (1, 2)})

    def test_no_test_fit(self):
        x = np.random.default_rng(46).normal(size=(40, 29))
        x[:, 1] = np.arange(40) % 2
        a = predict(x[:30], x[30:])
        x[31:] *= 100
        b = predict(x[:30], x[30:])
        for k in a:
            self.assertAlmostEqual(a[k][0], b[k][0])
