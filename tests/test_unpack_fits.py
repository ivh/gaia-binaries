"""The fits of the server as one table per model give the same as the single files."""
import contextlib
import io
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ingest
import unpack_fits


class Unpack(unittest.TestCase):
    def test_same_as_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.addCleanup(os.chdir, Path.cwd()); os.chdir(tmp)
            d = Path("root/fits/lin"); d.mkdir(parents=True); Path("root/fetched").mkdir()
            sids = [6100000000000000001 + i for i in range(6)]
            for i, s in enumerate(sids[:4]):
                Table(rows=[{"target": "a b", "chi2": 1 / (i + 3), "dra*": -i * 1.1, "orb6": ""}]).write(d / f"{s}_joint.ecsv")
            (d / f"{sids[4]}.failed").write_text("exit 1\n"); (d / f"{sids[0]}.log").write_text("x")
            (d / f"{sids[5]}_joint.ecsv").write_text("# %ECSV 1.0\n")  # just being written
            Path("root/fits/LSF").write_text("v2\n"); Path("root/fetched/t.done").touch()
            want, failed = ingest.fits_table(d, sids)
            with tarfile.open("a.tar.zst", "w:zst") as t:
                t.add("root")
            Path("root").rename("old")
            with contextlib.redirect_stdout(io.StringIO()), patch.object(sys, "argv", ["x", "a.tar.zst"]):
                unpack_fits.main()
            got, failed2 = ingest.fits_table(d, sids)
            pd.testing.assert_frame_equal(got, want)
            self.assertEqual((failed, failed2, Path("root/fits/LSF").read_text(), Path("root/fetched/t.done").exists()), ({sids[4]}, {sids[4]}, "v2\n", True))
            # a star fitted later on its own is added, in the order of the list
            d.mkdir(); Table(rows=[{"target": "a", "chi2": 5., "dra*": 6., "orb6": ""}]).write(d / f"{sids[4]}_joint.ecsv")
            got, failed = ingest.fits_table(d, sids[::-1])
            self.assertEqual((got.index.tolist(), failed), (sids[4::-1], set()))


if __name__ == "__main__":
    unittest.main()
