import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ingest


class CatalogueRangeTest(unittest.TestCase):
    def test_range_and_secondary(self):
        sid = 2**60
        cat = pd.DataFrame(dict(
            source_id=[sid + i for i in range(7)],
            rho=[39., 40., 250., 250.01, 450., 601., 220.],
            cls=["near_floor", "pair", "pair", "pair", "null", "suspect", "outside_range"],
            detected=[True, True, True, True, False, False, False],
            warn=["", "red", "", "", "", "", ""],
            model=["lin", "lin", "quad", "lin", "lin", "lin", "quad"],
            chi2_lin=[30., 30., 30., 300., 300., 300., 300.], chi2_quad=[300., 300., 101., 30., 30., 30., 30.],
            dof=[100] * 7,
        ))
        rp = pd.DataFrame(dict(target=[sid, sid+1, sid+1, sid+3, sid+4],
                               source_id_secondary=[sid, sid+2, sid+1, sid+3, sid+4],
                               separation=[2000., 1500., 3000., 1599., 1601.]))
        with tempfile.TemporaryDirectory() as root:
            rp.to_parquet(Path(root) / "resolved_pair.parquet")
            ingest.apply_range(cat, root)
            ingest.apply_range(cat, root)
        self.assertEqual(cat.cls.tolist(), ["near_floor", "pair", "pair", "outside_range", "null", "suspect", "pair"])
        self.assertEqual(cat.detected.tolist(), [True, True, True, False, False, False, True])
        self.assertEqual(cat.warn.tolist(), ["dr4_secondary", "red,dr4_secondary,near_neighbour", "poor_fit", "poor_fit,dr4_secondary,near_neighbour", "dr4_secondary", "", ""])

    def test_bad_windows(self):
        n = 5
        cat = pd.DataFrame(dict(source_id=range(n), status="ok", rho=[80., 30., 80., 80., 300.], q=[.01, .01, .5, .01, .01],
                                cls=["pair", "near_floor", "null", "suspect", "outside_range"], detected=[True, True, False, False, False],
                                flag=["", "", "", "lpv", ""], warn="", model="lin", chi2_lin=30., chi2_quad=30., dof=100))
        before = cat.copy()
        with tempfile.TemporaryDirectory() as root:
            def counts(bad):
                pd.DataFrame(dict(source_id=range(n), n_win=100, n_bad=bad)).to_parquet(Path(root) / "gates.parquet")
                ingest.apply_gates(cat, root)
                ingest.apply_range(cat, root)
            for _ in range(2):
                counts([6] * n)
                self.assertEqual(cat.cls.tolist(), ["suspect"] * n)
                self.assertFalse(cat.detected.any())
                self.assertEqual(cat.flag.tolist(), ["bad_windows"] * 3 + ["lpv,bad_windows", "bad_windows"])
            counts([5] * n)
        for c in ("cls", "detected", "flag", "warn"):
            self.assertEqual(cat[c].tolist(), before[c].tolist())

    def test_bad_windows_removed_before_the_fit(self):
        cat = pd.DataFrame(dict(source_id=range(5), status="ok", rho=80., q=.01, cls="pair", detected=True, flag="", warn="",
                                n_win=[100, 99, 500, 500, 500], n_drop_gate=pd.array([6, 6, 6, 6, None], dtype="Int64")))
        with tempfile.TemporaryDirectory() as root:
            pd.DataFrame(dict(source_id=range(5), n_win=100, n_bad=6)).to_parquet(Path(root) / "gates.parquet")
            pd.DataFrame(dict(target=[2, 2, 3], source_id_secondary=9, separation=[3000., 1900., 2100.])).to_parquet(Path(root) / "resolved_pair.parquet")
            ingest.apply_gates(cat, root)
        self.assertEqual(cat.cls.tolist(), ["pair", "suspect", "suspect", "pair", "suspect"])
        self.assertEqual(cat.neighbour_sep.fillna(0).tolist(), [0, 0, 1900, 2100, 0])
