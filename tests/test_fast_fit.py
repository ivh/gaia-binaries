"""The compiled fitter and shared seeds must preserve the independent NumPy fits."""
import os
import runpy
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.table import Table

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import fit_native
import full_run
import lsf


def windows():
    rng = np.random.default_rng(42)
    for tid in range(12):
        angle = tid * 137.5
        year = 2015 + 0.42 * tid
        sep = (84 + 2 * (year - 2017)) * np.sin(np.radians(angle)) - 61 * np.cos(np.radians(angle))
        for _ in range(4):
            x = 58.9 * (np.arange(18) - 8.5) + rng.uniform(-25, 25)
            p = rng.poisson(1e5 * (profile(x) + 0.3 * profile(x - sep)) + 12)
            yield dict(tid=tid, theta=angle, year=year, x=x, p=p.astype(float))


def profile(x):
    return np.exp(-0.5 * (x / 48)**2) / 2


class Fits(unittest.TestCase):
    def test_pending(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("images/t", "fetched", "fits/lin", "fits/quad"):
                (root / name).mkdir(parents=True)
            (root / "fetched/t.done").touch()
            for sid in range(4):
                (root / f"images/t/{sid}.parquet").write_bytes(bytes(1 + 10 * sid))
            (root / "fits/lin/1_joint.ecsv").touch()
            (root / "fits/quad/1.failed").touch()
            (root / "fits/quad/2_joint.ecsv").touch()
            tiles = {"t": [(s, 10.) for s in range(5)]}
            jobs = full_run.pending(root, tiles)
            self.assertEqual([(sid, m) for sid, _, _, m in jobs],
                             [(3, ["lin", "quad"]), (2, ["lin"]), (0, ["lin", "quad"])])
            self.assertEqual([j[0] for j in full_run.pending(root, tiles, ["quad"])], [3, 0])

    @unittest.skipUnless(shutil.which(os.environ.get("CC", "cc")), "requires a C compiler")
    def test_native(self):
        with tempfile.TemporaryDirectory() as d, patch.object(fit_native, "library_path", return_value=Path(d) / "fit.so"):
            fit_native.build()
            root = Path(d)
            reference = self.run_fit(root / "lin", "numpy")
            self.run_fit(root / "quad", "numpy", "--quad")
            model = self.run_fit(root / "both", "native", "--also-quad", str(root / "second"))
            for old, new in (("lin", "both"), ("quad", "second")):
                tables = [Table.read(root / name / "1_joint.ecsv") for name in (old, new)]
                self.assertEqual(tables[0].colnames, tables[1].colnames)
                for key in tables[0].colnames:
                    if tables[0][key].dtype.kind in "if":
                        np.testing.assert_allclose(tables[0][key], tables[1][key], rtol=1e-8, atol=1e-8, err_msg=key)

            # Exercise partial regridding, clipped lookups and a supplied x0.
            sep = np.linspace(-560., 560., model["NW"])
            starts = model["PK"].copy()
            results = []
            for fit in (reference, model):
                fn = fit["window_model"]
                fit["WARM"].update(x0=starts, wsep=sep + np.arange(len(sep)), f=.15)
                results.append([fn(sep, .15), fn(sep, .15, warm=True), fn(sep, 1.2, x0_init=starts)])
            np.testing.assert_array_equal(*results)

    @staticmethod
    def run_fit(out, backend, *extra):
        script = str(SCRIPTS / "joint_fit.py")
        argv = [script, "1.parquet", "unused", "--noplot", "--output-dir", str(out), "--wide", *extra]
        with (patch.dict(os.environ, GAIA_FIT_BACKEND=backend), patch.object(sys, "argv", argv),
              patch.object(lsf, "read_windows", return_value=list(windows())), patch.object(lsf, "cached_lsfs"),
              patch.object(lsf, "get_lsf", return_value=profile), redirect_stdout(None)):
            return runpy.run_path(script)
