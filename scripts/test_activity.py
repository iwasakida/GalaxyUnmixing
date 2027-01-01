import unittest

import numpy as np
import pandas as pd
from activity_match import assign, features
from activity_obs import classify
from activity_transfer import support


class ActivityTests(unittest.TestCase):
    def test_emission_screen(self):
        f = np.array(
            [
                [30.0, 30, 30, 30, 30],
                [10, 10, 10, 10, 10],
                [4, 9, 1, 5, 5],
                [4, 30, 5, 4, 4],
            ]
        )
        mask = np.zeros_like(f)
        mask[0, 3] = 1
        valid, emit, strict, main = classify(
            f, np.ones_like(f), mask, np.array([5, 5, 5, 5, 2]), np.zeros(5)
        )
        np.testing.assert_array_equal(main, [True, False, True, False, False])
        np.testing.assert_array_equal(strict, [True, False, False, False, False])
        self.assertEqual(emit.sum(), 3)
        self.assertEqual(valid.sum(), 4)

    def test_weak_is_unresolved(self):
        q = features(
            pd.DataFrame({"f0": [0, 1], "f1": [0, 3], "logM": [10.0, 10.0]}), "f"
        )
        self.assertTrue(np.isnan(q.frac[0]))
        self.assertEqual(q.radial[0], 0)
        self.assertAlmostEqual(q.frac[1], 0.75)
        self.assertTrue(q.active[1])

    def test_max_pairs(self):
        i, j = assign(np.array([[0.1, 1.0], [0.2, 1e6], [1e6, 1e6]]))
        np.testing.assert_array_equal(i, [0, 1])
        np.testing.assert_array_equal(j, [1, 0])

    def test_neighbor_hosts(self):
        a = np.repeat(np.arange(6.0), 3)[:, None]
        np.testing.assert_allclose(support(a, np.array([[0.0], [6.0]])), [0.8, 1.0])


if __name__ == "__main__":
    unittest.main()
