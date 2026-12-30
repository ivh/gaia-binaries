import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ingest import BOOT_FACTOR, F_FLOOR, FLOOR, SYS, flux_error, params, position_error  # noqa: E402


class PositionError(unittest.TestCase):
    def test_terms(self):
        self.assertAlmostEqual(position_error(0.0, 100.0, 1.0), np.hypot(FLOOR, SYS))
        self.assertAlmostEqual(position_error(1.0, 1e9, 1.0), np.hypot(BOOT_FACTOR, FLOOR))
        self.assertGreater(position_error(0.1, 50.0, 0.1), position_error(0.1, 50.0, 0.5))
        self.assertGreater(position_error(0.1, 50.0, 0.1), position_error(0.1, 90.0, 0.1))

    def test_flux_ratio(self):
        self.assertAlmostEqual(flux_error(0.0, 1e9, 0.5), F_FLOOR)
        self.assertAlmostEqual(flux_error(0.0, 100.0, 1.0), np.hypot(F_FLOOR, 2 * SYS / 100))
        self.assertGreater(flux_error(0.001, 40.0, 0.2), flux_error(0.001, 90.0, 0.2))

    def test_position_angle_and_missing_errors(self):
        c = pd.DataFrame({"rho": [50.0, 50.0], "pa": [10.0, 10.0], "f": [0.2, 0.2], "e_rho": [0.3, np.nan], "e_pa": [np.degrees(0.3 / 50), np.nan]}, index=[1, 2])
        p = params(c)
        self.assertAlmostEqual(np.radians(p.e_pa[1]) * 50, p.e_rho[1])
        self.assertTrue(p.loc[2, ["e_rho", "e_pa"]].isna().all())


if __name__ == "__main__":
    unittest.main()
