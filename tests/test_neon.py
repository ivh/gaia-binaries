"""The run on the server with a few stars: tile markers, stop and resume, refusal of changed code, status without paths, archive."""
import argparse
import contextlib
import io
import json
import os
import signal
import sys
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from astropy.table import Table

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import neon

FAKE = """import sys, time
from pathlib import Path
from astropy.table import Table
t, root = Table.read(sys.argv[2]), Path(sys.argv[3])
for m in ("lin", "quad"):
    (root / "fits" / m).mkdir(parents=True, exist_ok=True)
for s in t["source_id"]:
    if (root / f"fits/lin/{s}_joint.ecsv").exists():
        print("have", s, flush=True); continue
    time.sleep(SLEEP)
    for m in ("lin", "quad"):
        (root / f"fits/{m}/{s}_joint.ecsv").write_text("x")
    print(Path.cwd() / "fitted", s, flush=True)
"""


class Neon(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        for d in ("scripts", "images/a", "images/b", "www", "data/targets"):
            (root / d).mkdir(parents=True)
        for f in ("one", "two"):
            (root / "scripts" / f).write_text(f)
        for name, sids in (("targets", [1, 2, 3]), ("control_list", [4])):
            Table(dict(source_id=sids, g=[12.] * len(sids), tile=["a", "a", "b"][:len(sids)])).write(root / f"data/targets/{name}.ecsv")
        for f in ("a/1", "a/2", "a/4"):
            (root / f"images/{f}.parquet").write_bytes(b"PAR1....PAR1")
        (root / "images/b/3.parquet").write_bytes(b"PAR1....")
        new = dict(ROOT=root, HERE=root / "scripts", CONFIG=root / "data/neon.json", CHECKED=root / "data/neon_checked.json", UNIT_FILE=root / "no.service", CODE=["scripts/one", "scripts/two"], EVERY=0.1)
        for k, v in new.items():
            p = patch.object(neon, k, v); p.start(); self.addCleanup(p.stop)
        old = signal.getsignal(signal.SIGTERM); self.addCleanup(signal.signal, signal.SIGTERM, old)
        with contextlib.redirect_stdout(io.StringIO()):
            neon.setup(argparse.Namespace(images=root / "images", status=root / "www", nodes="", j=2))
        neon.CHECKED.write_text(json.dumps(dict(code=neon.code_hash(), commit="abc")))

    def work(self, sleep):
        (self.root / "scripts/full_run.py").write_text(FAKE.replace("SLEEP", str(sleep)))
        neon.work(argparse.Namespace(stage="default"))

    def status(self):
        return json.loads((self.root / "www/status.json").read_text())

    def test_images(self):
        n, missing = neon.images_of("data/targets/targets.ecsv", neon.DATA)
        self.assertEqual((n, missing), (3, [("b", 3)]))
        self.assertEqual([p.name for p in (self.root / neon.DATA / "fetched").iterdir()], ["a.done"])
        (self.root / "images/b/3.parquet").write_bytes(b"PAR1....PAR1")
        self.assertEqual(neon.images_of("data/targets/targets.ecsv", neon.DATA)[1], [])
        self.assertTrue((self.root / neon.DATA / "fetched/b.done").exists())

    def test_stop_resume_pack(self):
        threading.Timer(3, os.kill, (os.getpid(), signal.SIGTERM)).start()
        with self.assertRaises(SystemExit):
            self.work(60)
        self.assertEqual((self.status()["state"], self.status()["lin"]), ("stopped", 0))
        with self.assertRaises(SystemExit):
            neon.pack(argparse.Namespace(stage="default", partial=False))
        fits = self.root / neon.DATA / "fits/lin"
        for f in ("9_joint.ecsv", "9.log"):
            (fits / f).touch()
        with contextlib.redirect_stdout(io.StringIO()):  # no fits of the control sample yet
            neon.pack(argparse.Namespace(stage="default", partial=True))
        with tarfile.open(self.root / "data/fits_v2_default_partial.tar.zst") as t:
            self.assertEqual([Path(x).name for x in t.getnames() if "/lin/" in x], ["9_joint.ecsv"])
        for f in ("9_joint.ecsv", "9.log"):
            (fits / f).unlink()
        self.work(0)
        for lst, root, _ in neon.STAGES["default"]:
            neon.images_of(lst, root)
        s = self.status()
        self.assertEqual((s["state"], s["stars"], s["lin"], s["quad"], s["failed"], s["commit"]), ("finished", 4, 4, 4, 0, "abc"))
        self.assertNotIn(str(self.root), json.dumps(s))
        with contextlib.redirect_stdout(io.StringIO()):
            neon.pack(argparse.Namespace(stage="default", partial=False))
        with tarfile.open(self.root / "data/fits_v2_default.tar.zst") as t:
            self.assertEqual(sum(n.endswith("_joint.ecsv") for n in t.getnames()), 8)
            self.assertIn(f"{neon.DATA}/fetched/a.done", t.getnames())

    def test_maps(self):
        import pandas as pd
        (self.root / neon.paths.LISTS).mkdir(parents=True)
        for f, n in ((neon.paths.MAPS, 3), (neon.paths.MAPS_CONTROL, 1)):
            pd.DataFrame(dict(source_id=range(n))).to_parquet(self.root / f)
        (self.root / "scripts/site_plots.py").write_text(
            "import sys\nfrom pathlib import Path\nimport pandas as pd\nd = Path(sys.argv[3]); d.mkdir(parents=True, exist_ok=True)\n"
            "for s in pd.read_parquet(sys.argv[1]).source_id: (d / f'{Path(sys.argv[2]).name}_{s}.rmap').touch()\n")
        neon.same_catalogue()
        neon.work(argparse.Namespace(stage="maps"))
        s = self.status()
        self.assertEqual((s["state"], s["stars"], s["maps"]), ("finished", 4, 4))
        neon.same_catalogue()
        pd.DataFrame(dict(source_id=range(2))).to_parquet(self.root / neon.paths.MAPS)
        with self.assertRaises(SystemExit):
            neon.same_catalogue()

    def test_changed_code(self):
        threading.Timer(1, (self.root / "scripts/one").write_text, ("other",)).start()
        with self.assertRaises(SystemExit):
            self.work(60)
        self.assertIn("changed", self.status()["state"])
        with self.assertRaises(SystemExit):
            self.work(0)


if __name__ == "__main__":
    unittest.main()
