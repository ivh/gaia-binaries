import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import q_validate


class MainContamination(unittest.TestCase):
    @patch.object(q_validate, "HB", [1., 2.])
    def test_outside_detections_are_neither_main_nor_failures(self):
        # Each library has four nulls. One enters the main range, one lies
        # outside, two fail. Three of the five targets pass at some separation.
        ok = np.ones(10, bool)
        null = np.tile([True, True, True, True, False], 2)
        accepted = np.tile([True, True, False, False, True], 2)
        rho = np.array([40, 35, 90, 90, 75, 250, 260, 90, 90, 75])
        g = np.repeat([10., 11.], 5)
        result = q_validate.main_contamination(ok, null, accepted, accepted & null, rho, np.ones(10), g)
        self.assertEqual(result["detections"], 4)
        self.assertEqual(result["above200"], 1)
        self.assertEqual(result["all_null"], 2.5)
        self.assertEqual(result["envelope"], 2)
        with self.assertRaises(ValueError):
            q_validate.main_contamination(ok, null, accepted, null, rho, np.ones(10), g)
