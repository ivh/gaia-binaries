import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ingest import red_fakes, red_rule  # noqa: E402


class TestRedRule(unittest.TestCase):
    def frame(self, lsf=None):
        c = pd.DataFrame(dict(rho=[20.0, 20, 50, 50, 50], f=[0.9, 0.1, 0.9, 0.1, 0.9], detected=[True, True, True, True, False]))
        return c if lsf is None else c.assign(lsf=lsf)

    def test_v1_close_and_bright_also_for_lpv(self):
        for c in (self.frame(), self.frame("v1")):  # catalogues without the column are v1
            for name in ("red", "lpv"):
                self.assertEqual(red_fakes(c, name, pd.Series(True, c.index)).tolist(), [True, False, True, False, False])

    def test_v2_only_red_and_below_40(self):
        c = self.frame("v2")
        self.assertEqual(red_fakes(c, "red", pd.Series(True, c.index)).tolist(), [True, True, False, False, False])
        self.assertFalse(np.any(red_fakes(c, "lpv", pd.Series(True, c.index))))
        self.assertLess(red_rule(c)["bprp"], 3)


if __name__ == "__main__":
    unittest.main()
