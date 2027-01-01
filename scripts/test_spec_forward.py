import unittest

import numpy as np
from spec_forward import LIB, bracket, library, refit


class SpectralTests(unittest.TestCase):
    def test_bounds(self):
        grid = np.array([-1.0, 0.0, 0.2])
        x = np.array([-2.0, -0.25, 0.3])
        terms = bracket(grid, x)
        np.testing.assert_allclose(sum(w for _, w in terms), 1)
        np.testing.assert_allclose(
            sum(grid[j] * w for j, w in terms), [-1.0, -0.25, 0.2]
        )

    @unittest.skipUnless(LIB.exists(), "restore E-MILES first")
    def test_recover_mixture(self):
        _, _, labels, flux, idx, *_ = library()
        sub = idx[[3, 39]]
        mix = np.array([0.12, 0.88])
        x = flux[:, sub] @ mix
        np.testing.assert_allclose(
            refit((x / x.mean())[None])[0], mix @ labels[sub], atol=1e-6
        )
