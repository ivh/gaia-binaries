import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lsf
import ingest
from fit_solutions import alternative
from saturation import keep


class CleanWindows(unittest.TestCase):
    def test_signed_gates_saturation_and_charge(self):
        # At G=9.5 gate 8 is usable, ungated is saturated even when its measured flux is small.
        gates = [0, 0, 8, 24, 40, 72, -120, 0, 9, 8]
        nac = [0, 0] + [12] * 7 + [1]
        samples = []
        for i in range(2, 10):
            w = np.zeros((18, nac[i]))
            w[9, 0] = {2: 100000., 8: 200000.}.get(i, 1000.)
            samples.extend(w.ravel())
        r = dict(source_id=1, transit_id=200_000_000_000 << 17, ccd_row=1, g_class=0,
                 n_samp_al=[18]*10, n_samp_ac=nac, sample_pos_al=[0]*10,
                 sample_size_al=[58.9]*10, scan_pos_angle=[0]*10, gates=gates, af19_samples=samples)
        dropped = dict(shape=0, gate=0, sat=0)
        with patch.object(lsf, "colour_of", return_value=1.), patch.object(Table, "read", return_value=[r]):
            wins = lsf.read_windows("test.csv", g=9.5, rejected=dropped)
        self.assertEqual(dropped, dict(shape=1, gate=4, sat=1))
        self.assertEqual([w["strip"] for w in wins], [2, 8])
        np.testing.assert_allclose([w["Q"] for w in wins], [0.1, 0.2])
        np.testing.assert_array_equal(keep("strict", 9.5, gates[2:9]), [True, False, False, False, False, False, True])


class Alternative(unittest.TestCase):
    def test_catalogue_follows_chosen_model(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "fetched").mkdir()
            (root / "fetched/one.done").touch()
            targets = Table(dict(source_id=[1, 2], g=[12., 12.], tile=["one", "one"]))
            for name in ("ecl_lat", "ruwe", "mp", "hamp", "hamp_p90"):
                targets[name] = [1., 1.]
            targets.write(root / "targets.ecsv")
            for model in ["lin", "quad"]:
                folder = root / "fits" / model
                folder.mkdir(parents=True)
                for sid in [1, 2]:
                    quad = model == "quad"
                    chi = 500 - (100 if quad and sid == 2 else 0)
                    row = dict(chi2=chi, chi2_single=2000, chi2_opp=510, chi2_alt=chi+10,
                               n_win=100, n_tr=20, dof=1593, tref=2017.5, rho=100., pa=90., f=.1,
                               window_g=12., n_drop_gate=7, n_drop_sat=2, n_drop_shape=0, alt_f=.4 if quad else .2)
                    row["dra*"], row["ddec"] = 100., 0.
                    if quad:
                        row["alt_acc_ra*"] = 3.
                    Table(rows=[row]).write(folder / f"{sid}_joint.ecsv")
            (root / "fits/LSF").write_text("v2 test clean2d-1\n")
            with patch.object(ingest, "Q_MAP", root / "no-map"):
                c = ingest.build(root / "targets.ecsv", root)
            np.testing.assert_equal(c.alt_f.values, [.2, .4])
            np.testing.assert_equal(c.alt_acc_ra.values, [np.nan, 3.])
            np.testing.assert_allclose(c.alt_dchi2_win, [.1, .1])
            self.assertEqual(c.n_drop_gate.tolist(), [7, 7])

    def setUp(self):
        self.q = np.array([80., 30., 0., 0., 0.04, 0., 0.])
        self.times = np.array([-2., 0., 2.])

    def test_duplicate_and_mirror_do_not_hide_motion(self):
        mirror = -self.q
        mirror[4] = self.q[4]
        near = self.q.copy()
        near[0] += 0.1
        moving = self.q.copy()
        moving[5] = 4.
        solutions = [(5., moving, None, True), (2., near, None, True), (3., mirror, None, True),
                     (4., moving, None, False), (1., self.q, None, True)]
        cost, q, rms = alternative(self.q, solutions, self.times)
        self.assertEqual(cost, 5.)
        np.testing.assert_equal(q, moving)
        self.assertAlmostEqual(rms, np.sqrt(128/3))

    def test_flux_and_absent_solution(self):
        q = self.q[:5]
        c, p, rms = alternative(q, [(1., q, None, True)], self.times)
        self.assertTrue(np.isnan(c) and np.isnan(p).all() and np.isnan(rms))
        faint = q.copy()
        faint[4] /= 2
        c, p, rms = alternative(q, [(2., faint, None, True)], self.times)
        self.assertEqual((c, p[4], rms), (2., 0.02, 0.))
