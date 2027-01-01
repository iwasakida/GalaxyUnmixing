import unittest

import numpy as np
import pandas as pd
from adapt_eval import DATA, OUT, ROOT, align
from adapt_mock import features


class Adapt(unittest.TestCase):
    def test_annuli(self):
        q = features([1, 0.2, 0.02, 0.1], [0.75, 0.3, 0.04, 0.4])
        np.testing.assert_allclose(
            [q["age"], q["Z"], q["fitgrad"], q["fitmean"]], [0.25, -0.1, -0.3, 0.25]
        )

    def test_fold_separation(self):
        rng = np.random.default_rng(21)
        a = rng.normal(size=(50, 4))
        b = rng.normal(size=(50, 4))
        fold = np.arange(50) % 5
        first = align(a, b, fold)
        b[0] += 100
        np.testing.assert_allclose(first[5], align(a, b, fold)[5])
        np.testing.assert_allclose(
            align(a, np.vstack([a, a]), np.repeat([0, 1], 50)),
            np.vstack([a, a]),
            atol=1e-10,
        )

    @unittest.skipUnless((OUT / "metrics.csv").exists(), "restore Step 21")
    def test_exclusion(self):
        a = pd.read_csv(DATA / "real.csv", dtype={"objid": str}).query("main")
        prior = pd.read_csv(ROOT / "results/history/real.csv")
        self.assertFalse(a.mangaid.isin(prior.mangaid).any())
        self.assertTrue(a.mangaid.is_unique and a.objid.dropna().is_unique)
        self.assertEqual(
            (len(a), a.major_post.count(), a.major_post.sum()), (1340, 377, 279)
        )
        q = pd.read_csv(OUT / "matched.csv")
        z = a.set_index("plateifu")
        self.assertEqual(len(set(q.pos) | set(q.neg)), 2 * len(q))
        for k, s in [("logM", 0.10), ("z", 0.01)]:
            self.assertLessEqual(
                abs(z.loc[q.pos, k].values - z.loc[q.neg, k].values).max(), s
            )
