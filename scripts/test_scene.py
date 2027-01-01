import unittest

import numpy as np
import pandas as pd
from scene_eval import DATA, DEST, KEY, Bootstrap, real, sim


class Scene(unittest.TestCase):
    def test_host_bootstrap(self):
        t = pd.DataFrame({"sid": [1, 2, 1, 2]})
        a = Bootstrap(t, 42).contrast(
            np.array([0.2, 0.3, 0.1, 0.2]), np.array([1, 1, 0, 0])
        )
        np.testing.assert_allclose(a, 10)

    def test_R23_recovery(self):
        t = sim(False)
        self.assertEqual(len(t), 5040)
        f = t[t.case == "base"]
        self.assertEqual((f.image == 1).sum(), 447)
        self.assertEqual((f.image == 0).sum(), 177)
        self.assertEqual(f.good.sum(), 1197)
        for a, b in [("base", "near"), ("dust", "both")]:
            p = t[t.case == a].set_index(KEY)
            q = t[t.case == b].set_index(KEY)
            ids = (
                pd.read_csv(DATA / "inputs.csv").query("count==0").set_index(KEY).index
            )
            np.testing.assert_allclose(p.loc[ids, "image"], q.loc[ids, "image"])

    def test_footprint(self):
        t = pd.read_csv(DATA / "companions.csv")
        self.assertTrue((np.hypot(t.x, t.y) <= 35).all() and (abs(t.z) <= 1000).all())
        self.assertFalse((t.sid == t.other).any())
        self.assertFalse(t.duplicated(KEY + ["other"]).any())

    def test_pairs(self):
        p = pd.read_csv(DEST / "pairs.csv")
        self.assertFalse(p.duplicated(["mode", "second"]).any())
        self.assertTrue((p.dm.abs() <= 0.1).all() and (p.dz.abs() <= 0.01).all())
        self.assertEqual(len(p[p["mode"] == "image"]), real().image.count())
