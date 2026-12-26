import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from lsf_v2_release import LSF2, exposure  # noqa: E402


class TestLSF2(unittest.TestCase):
    def setUp(self):
        self.lib = LSF2(ROOT / "lsf/v2/gaia_dr4_empirical_lsf_v2_faint.fits")
        self.arg = dict(fov=1, row=3, strip=5, gate=0, year=2017.0, charge=1.0, bp_rp=0.9)

    def test_normalised_and_finite(self):
        for gate in (0, 7, 9, 10, 11, 12):
            for c in (0.5, 0.9, 3.0, 6.0, np.nan):
                p = self.lib.profile(**self.arg | dict(gate=gate, bp_rp=c))
                self.assertTrue(np.isfinite(p).all())
                self.assertAlmostEqual(np.interp(np.arange(-530, 531, 58.9), self.lib.x, p).sum(), 1, delta=0.03)

    def test_core_broadens_with_charge(self):
        peak = [self.lib.profile(**self.arg | dict(charge=q)).max() for q in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 9.0)]
        self.assertTrue(np.all(np.diff(peak[:6]) < 0))
        self.assertEqual(peak[5], peak[6])  # no extrapolation beyond the calibrated charge

    def test_exposure_ignores_flags(self):
        self.assertEqual(exposure(7 + 32), exposure(7))


if __name__ == "__main__":
    unittest.main()
