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
            source_id=[sid + i for i in range(6)],
            rho=[39., 40., 200., 200.01, 450., 601.],
            cls=["near_floor", "pair", "pair", "pair", "null", "suspect"],
            detected=[True, True, True, True, False, False],
            warn=["", "red", "", "", "", ""],
        ))
        rp = pd.DataFrame(dict(target=[sid, sid+1, sid+1, sid+3, sid+4],
                               source_id_secondary=[sid, sid+2, sid+1, sid+3, sid+4]))
        with tempfile.TemporaryDirectory() as root:
            rp.to_parquet(Path(root) / "resolved_pair.parquet")
            ingest.apply_range(cat, root)
            ingest.apply_range(cat, root)
        self.assertEqual(cat.cls.tolist(), ["near_floor", "pair", "pair", "outside_range", "null", "suspect"])
        self.assertEqual(cat.detected.tolist(), [True, True, True, False, False, False])
        self.assertEqual(cat.warn.tolist(), ["dr4_secondary", "red,dr4_secondary", "", "dr4_secondary", "dr4_secondary", ""])
