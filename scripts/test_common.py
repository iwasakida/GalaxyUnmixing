import unittest

import numpy as np
from common_dust import screen
from common_fit import GOOD, W, dn, fit, library, ssp
from spec_forward import LIB


class ApertureTests(unittest.TestCase):
    def test_flat_fnu(self):
        self.assertAlmostEqual(dn(W**-2), 1.0)

    def test_screen(self):
        x = np.linspace(1.0, 2.0, len(W))
        np.testing.assert_allclose(screen(x, 0), x / np.median(x))
        self.assertGreater(dn(screen(x, 1)), dn(x))

    @unittest.skipUnless(LIB.exists(), "restore E-MILES")
    def test_known_template(self):
        from common_fit import DV
        from scipy.ndimage import gaussian_filter1d

        idx = library()[4][35]
        x = gaussian_filter1d(ssp()[:, idx], 120 / DV)
        a, z, _, vel, sig, rms, status = fit(x, GOOD, 6)
        self.assertGreater(status, 0)
        np.testing.assert_allclose([a, z], library()[2][idx], atol=0.01)
        self.assertLess(rms, 0.001)
        self.assertAlmostEqual(sig, 120, delta=2)
        self.assertLess(abs(vel), 1)

    def test_mask(self):
        for line in [4102, 4340, 4861, 5007]:
            self.assertFalse(GOOD[np.abs(W - line) < 5].any())
