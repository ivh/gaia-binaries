import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ingest import red_fakes  # noqa: E402


class TestRedRule(unittest.TestCase):
    def test_only_very_red_detections_below_40_mas(self):
        c = pd.DataFrame(dict(bp_rp=[2.7, 2.7, 2.7, 2.5, float("nan")], rho=[20.0, 50, 20, 20, 20], detected=[True, True, False, True, True]))
        self.assertEqual(red_fakes(c).tolist(), [True, False, False, False, False])


if __name__ == "__main__":
    unittest.main()
