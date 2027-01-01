import unittest

import numpy as np
import pandas as pd
from external_eval import auc_draws, bootstrap
from external_labels import OUT, labels


class External(unittest.TestCase):
    def test_stages(self):
        m = pd.DataFrame(
            0.0,
            index=range(5),
            columns=[
                "major",
                "minor",
                "maj_early",
                "maj_late",
                "maj_post",
                "min_early",
                "min_late",
                "min_post",
            ],
        )
        m["maj_post"] = [0.2, 0.7, 0.7, 0.7, 0.5]
        m["min_late"] = [0, 0, 0.8, 0.7, 0]
        np.testing.assert_allclose(labels(m).major_post, [0, 1, np.nan, np.nan, np.nan])

    def test_tied_auc(self):
        y = np.array([True, True, False, False])
        w = bootstrap(y, np.random.default_rng(0), 10)
        np.testing.assert_allclose(auc_draws(y, np.ones(4), w), 0.5)
        np.testing.assert_allclose(auc_draws(y, y.astype(float), w), 1.0)

    @unittest.skipUnless((OUT / "metrics.csv").exists(), "restore Step 20")
    def test_identities(self):
        d = pd.read_csv(OUT / "labels.csv", dtype={"objid": str})
        self.assertEqual(len(d), d.mangaid.nunique())
        q = d.dropna(subset=["major_post"])
        self.assertEqual((len(q), q.major_post.sum()), (35, 26))
        self.assertTrue(
            q.objid.is_unique and (q.sep_sdss <= 2).all() and (q.sep_manga <= 1).all()
        )
        self.assertTrue(q.plateifu.isin(pd.read_csv(OUT / "scores.csv").plateifu).all())
