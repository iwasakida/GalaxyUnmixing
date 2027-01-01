"""Boundary checks for particle contrasts, censoring, and shared support."""

import unittest

import numpy as np
from grad_memory import crossing
from grad_post import contrast
from grad_rank import overlap


class GradientTests(unittest.TestCase):
    def test_last_crossing_and_censoring(self):
        a = np.array([[10, 3, 8, 2], [10, 3, 7, 5], [0, 0, 0, 0]])
        np.testing.assert_allclose(crossing(a, np.arange(4)), [2.5, np.inf, np.nan])

    def test_apertures_and_particle_minimum(self):
        radii = np.repeat([0.49, 0.5, 1.0, 2.0], 30)
        age = np.repeat([1, 50, 2, 100], 30)
        keep = radii > 0

        def evaluate():
            return contrast(radii, 1, np.ones(120), age, 1 / age, keep)

        np.testing.assert_allclose(evaluate(), np.log10([0.5, 2]))
        keep[0] = False
        self.assertTrue(np.isnan(evaluate()).all())

    def test_three_projections_excluded_from_reference(self):
        x = np.repeat([0.0, 1.0, 3.0], 3)[:, None]
        # From 0 the fifth other projection is at 3. From 1 it is at 2.
        np.testing.assert_allclose(overlap(x, np.array([[0.0], [1.0]])), [1 / 3, 1 / 3])

    def test_ring_residuals(self):
        from grad_manga import summarize

        d = np.array([0.1, 0.4, 2.0, 2.3])
        x = np.array([[1.0, 3.0, 2.0, 4.0]])
        v = summarize(x, d)
        np.testing.assert_allclose(v, [-1, np.sqrt(1.25), 1])
        np.testing.assert_allclose(summarize(x + 7, d), v)

    def test_adjusted_estimate(self):
        from grad_controls import estimate

        x = np.array([[1, 0], [1, 0], [1, 1], [1, 1]])
        np.testing.assert_allclose(
            estimate(x, np.array([2, 2, 1, 1]), np.ones((4, 4))), -1
        )

    def test_constant_maps(self):
        from grad_manga import summarize

        np.testing.assert_allclose(
            summarize(np.ones((3, 4)), np.arange(4)), np.zeros(9)
        )

    def test_half_at_initial_interval(self):
        np.testing.assert_allclose(
            crossing(np.array([[2.0, 0.0]]), np.array([0.0, 0.15])), 0.075
        )

    def test_mass_weighted(self):
        r = np.repeat([0.1, 1.2], 30)
        m = np.ones(60)
        m[:15] = 3
        z = np.ones(60)
        z[:15] = 5
        np.testing.assert_allclose(contrast(r, 1, m, z, z, r > 0), np.log10(4))
