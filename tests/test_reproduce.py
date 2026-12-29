import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paths
import reproduce as r
import ingest

IDS = [6100000000000000001, 6100000000000000002, 6100000000000000003]


class Reproduction(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        self.table = Table(dict(source_id=IDS, tile=["one"] * 3))

    def test_seed(self):
        a = r.select(self.table, 2, 7)
        b = r.select(self.table[::-1], 2, 7)
        self.assertEqual(len(a), 2)
        self.assertEqual(set(a["source_id"]), set(b["source_id"]))

    def test_compare(self):
        ref = pd.DataFrame(dict(source_id=IDS, status=["ok", "ok", "failed"], cls=["pair", "null", "failed"],
                                model=["lin", "quad", None], wide=["lin", "", None], rho=[60., 21., np.nan],
                                pa=[0., 20., np.nan], f=[.1, .2, np.nan], q=[.01, .4, np.nan],
                                detected=[True, False, False]))
        got = ref.iloc[::-1].copy()
        got.loc[0, "pa"] = 360.
        self.assertEqual(r.compare(ref, got, "diff.csv")["different"], 0)
        got.loc[2, "pa"] = 10.
        got.loc[1, "cls"] = "pair"
        diff = r.compare(ref, got, "diff.csv")
        self.assertEqual(diff["columns"], {"pa": 1, "cls": 1})
        self.assertEqual(pd.read_csv("diff.csv").source_id.tolist(), IDS[1:])
        with self.assertRaises(SystemExit):
            r.compare(ref, got.iloc[:2], "diff.csv")

    def test_refit_plan(self):
        Path(paths.LISTS).mkdir(parents=True)
        self.table.write(paths.TARGETS)
        self.table[:2].write(paths.WIDE)
        images = Path("mirror/one")
        images.mkdir(parents=True)
        for sid in IDS:
            (images / f"{sid}.parquet").touch()
        args = SimpleNamespace(sample=3, seed=1, j=1, fetch=False, images=Path("mirror").resolve())
        with patch.object(r, "run") as run:
            r.refit(args, r.TARGETS)
        default, wide, ingest = [c.args for c in run.call_args_list]
        self.assertEqual(default[:2], ("full_run", "fit"))
        self.assertEqual(wide[-3:], ("--fits", "fits_wide", "--extra=--wide"))
        self.assertEqual(list(Table.read(wide[2])["source_id"]), IDS[:2])
        self.assertEqual(ingest[0], "ingest")
        self.assertTrue(Path(paths.FITS, "fetched/one.done").exists())

    def test_only_failed_source(self):
        table = self.table[:1]
        for key in ["g", "ecl_lat", "ruwe", "mp", "hamp", "hamp_p90"]:
            table[key] = [1.]
        table.write("target.ecsv")
        Path("fetched").mkdir()
        Path("fetched/one.done").touch()
        Path("fits/lin").mkdir(parents=True)
        Path(f"fits/lin/{IDS[0]}.failed").touch()
        for earlier in (None, "v2 test\n"):  # no LSF recorded, or the window cuts of before
            if earlier:
                Path("fits/LSF").write_text(earlier)
            with self.assertRaises(SystemExit):
                ingest.build("target.ecsv", ".")
        Path("fits/LSF").write_text("v2 test clean2d-1\n")
        row = ingest.build("target.ecsv", ".").iloc[0]
        self.assertEqual((row.flag, row.cls), ("too_bright", "suspect"))  # G = 1: no window is left without saturation
        self.assertEqual(row.status, "failed")
        self.assertFalse(row.detected)
        self.assertTrue(np.isnan(row.rho))
        table["g"] = [12.]
        table.write("target.ecsv", overwrite=True)
        row = ingest.build("target.ecsv", ".").iloc[0]
        self.assertEqual((row.flag, row.cls, row.status), ("", "failed", "failed"))
