import unittest

import numpy as np
from ab_data import SETS, normalized, scalars
from ab_eval import auc_boot, metric
from ab_tab import design, features, residualize


class AblationTests(unittest.TestCase):
    def test_no_d(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(220, 3))
        f = rng.normal(size=(220, 6, 24))
        z = x.copy()
        z[:, 2] = np.nan
        np.testing.assert_array_equal(
            scalars(x, 0, np.arange(165)), scalars(z, 0, np.arange(165))
        )
        for k in SETS:
            a = design(x, f, 0, k)
            b = design(z, f, 0, k)
            np.testing.assert_array_equal(a, b)
            b[165:] += 10
            np.testing.assert_allclose(residualize(a, 2)[:165], residualize(b, 2)[:165])

    def test_maps(self):
        rng = np.random.default_rng(46)
        a = rng.random((3, 3, 6, 64, 64)).astype("f")
        a[:, :, 5] = 1
        x = features(a)
        b = a.copy()
        b[:, :, 2] *= 2
        np.testing.assert_allclose(
            features(b)[:, [0, 1, 3, 4, 5]], x[:, [0, 1, 3, 4, 5]]
        )
        b = a.copy()
        b[2] += 1
        np.testing.assert_array_equal(
            normalized(a, [0, 1])[0][:2], normalized(b, [0, 1])[0][:2]
        )

    def test_ties(self):
        y = np.array([0, 0, 1, 1])
        p = np.full(4, 0.5)
        self.assertEqual(metric(y, p).tolist(), [0.5, 0.25])
        self.assertTrue((auc_boot(y, p, np.random.default_rng(46))[0] == 0.5).all())
