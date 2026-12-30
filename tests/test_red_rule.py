import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ingest import add_caches  # noqa: E402


class TestRedStars(unittest.TestCase):
    def test_red_detections_keep_their_class(self):
        c = pd.DataFrame(dict(source_id=np.array([1, 2, 3], np.int64), status="ok", rho=[20.0, 50, 20], detected=True, cls=["near_floor", "pair", "near_floor"], flag="", warn="",
                              f=0.5, q=1e-3, q_nss=1e-3, wide="", dof=4000, chi2_lin=1000.0, chi2_quad=1000.0, model="lin", n_win=500, g=12.0))
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                Path("data").mkdir()
                Table(dict(source_id=[1, 2, 3], bp_rp=[2.7, 2.7, 1.0])).write("data/colours.ecsv")
                out = add_caches(c, "data/xmatch")
            finally:
                os.chdir(here)
        self.assertEqual(out.cls.tolist(), ["near_floor", "pair", "near_floor"])
        self.assertTrue(out.detected.all())
        self.assertEqual(out.warn.str.contains("red").tolist(), [True, True, False])


if __name__ == "__main__":
    unittest.main()
