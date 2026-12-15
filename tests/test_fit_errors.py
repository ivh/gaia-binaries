import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hessian_refresh as refresh
from fit_errors import formal_errors


class FormalErrors(unittest.TestCase):
    def test_curvature(self):
        for n in (5, 7):
            q = np.arange(1., n + 1)

            def evaluate(A):
                def loss(x):
                    return (x - q) @ A @ (x - q)
                return np.hstack(formal_errors(loss, q, 4, 1))

            good = np.eye(n)
            np.testing.assert_allclose(evaluate(good), [2.] * (n + 1) + [np.degrees(2 / np.sqrt(5))])
            saddle = good.copy()
            saddle[:3, :3] = 3 * np.eye(3) - 2
            self.assertTrue((np.diag(np.linalg.inv(saddle)) > 0).all())
            for bad in (saddle, np.zeros_like(good), np.full_like(good, np.nan)):
                self.assertTrue(np.isnan(evaluate(bad)).all())

    def test_refresh(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "1_joint.ecsv"
            names = ["dra*", "ddec", "mu_ra*", "mu_dec", "f", "acc_ra*", "acc_dec"]
            row = dict(tref=2017., n_win=100, chi2=200., dof=100, eb_f=.1)
            row.update(dict.fromkeys(names, 1.))
            row.update(dict.fromkeys(["e_" + k for k in names + ["rho", "pa"]], .02))
            Table(rows=[row], meta={"hessian": "refreshed"}).write(path)
            job = ("unused", "unused", path)
            with patch.object(refresh, "SRC", "NW=100\nTREF=2017.\ndef chi2(q): return 1."):
                self.assertEqual(refresh.one(job), (path, "nan"))
            new = Table.read(path)
            self.assertEqual(new.meta["hessian"], refresh.VERSION)
            for k, v in row.items():
                if k.startswith("e_"):
                    self.assertTrue(np.isnan(new[k][0]))
                else:
                    self.assertEqual(new[k][0], v)
            before = path.read_bytes()
            with patch.object(refresh, "SRC", "NW=10\nTREF=2017."):
                self.assertIn("failed", refresh.one(job)[1])
            self.assertEqual(path.read_bytes(), before)
