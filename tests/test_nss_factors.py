import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nss_beta_eff as nss


class ParallaxFactors(unittest.TestCase):
    def test_fetch_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(nss, "FACTORS", Path(tmp) / "parallax"):
            img = Path(tmp) / "12.parquet"
            pq.write_table(pa.table({"source_id": [12, 12], "transit_id": [7, 8]}), img)

            def fetch(table, ids, dest, columns):
                self.assertEqual((table, ids), ("EpochImage", [12]))
                self.assertEqual(columns, ["source_id", "transit_id", "parallax_factor_al"])
                pq.write_table(pa.table({"source_id": [12, 12], "transit_id": [8, 7],
                                         "parallax_factor_al": [-.4, .9]}), Path(dest) / img.name)

            with patch.object(nss.L, "read_windows", return_value=[{"tid": 7}, {"tid": 8}]), \
                    patch("dza.fetch", side_effect=fetch) as mock, patch.dict(os.environ, GAIA_OFFLINE="0"):
                nss.prepare_factors({12: img})
                os.environ["GAIA_OFFLINE"] = "1"
                nss.prepare_factors({12: img})
                mock.assert_called_once()
            self.assertNotIn("parallax_factor_al", pq.read_schema(img).names)
            path = Path(tmp) / "parallax" / img.name
            self.assertEqual(nss.factor_map(path, 12, {7, 8}), {7: .9, 8: -.4})
            with self.assertRaises(ValueError):
                nss.factor_map(path, 12, {9})
            with self.assertRaises(ValueError):
                nss.factor_map(path, 13, {7})

    def test_duplicate_or_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "12.parquet"
            for tid, pf in [(7, .3), (8, None), (8, float("nan"))]:
                pq.write_table(pa.table({"source_id": [12, 12], "transit_id": [7, tid],
                                         "parallax_factor_al": [.9, pf]}), path)
                with self.assertRaises(ValueError):
                    nss.factor_map(path, 12, {7, 8})
