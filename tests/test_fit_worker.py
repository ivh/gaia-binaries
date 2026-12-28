"""Many fits in one process: exit statuses, logs, crashes and replacement, with a stand-in for joint_fit.py. fit_native and joint_fit are tested elsewhere."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import fit_jobs

FAKE = """import os, signal, sys
print(os.getpid(), "leak" in globals())
leak, name = 1, os.path.basename(sys.argv[1])
os.write(1, b"77\\n")
if name == "exit.parquet": sys.exit("no windows")
if name == "error.parquet": raise ValueError("bad")
if name == "crash.parquet": os._exit(3)
if name == "kill.parquet": os.kill(os.getpid(), signal.SIGTERM)
"""


class Worker(unittest.TestCase):
    def test_worker(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shutil.copy(SCRIPTS / "fit_worker.py", d)
            (d / "joint_fit.py").write_text(FAKE)
            w, real = fit_jobs.Worker(), fit_jobs.command

            def command(script, node):
                cmd, env = real(script, node)
                return [*cmd[:-1], str(d / script)], env

            def fit(name):
                rc = w.run(d / f"{name}.parquet", "lib", {"lin": d}, [], 1, {})
                return rc, (d / f"{name}.log").read_text().split("\n")

            with patch.object(fit_jobs, "command", command), patch.object(fit_jobs.Worker, "LIFE", 5):
                rc, a = fit("one")
                self.assertEqual((rc, a[0].split()[1]), (0, "False"))
                pid = a[0].split()[0]
                rc, b = fit("exit")
                self.assertEqual((rc, b), (1, [f"{pid} False", "no windows", ""]))
                rc, b = fit("error")
                self.assertEqual((rc, b[0], b[-2]), (1, f"{pid} False", "ValueError: bad"))
                self.assertEqual(fit("crash")[0], 3)
                rc, b = fit("two")
                self.assertEqual(rc, 0)
                self.assertNotEqual(b[0].split()[0], pid)
                self.assertEqual(fit("kill")[0], -15)
                pids = [fit("many")[1][0].split()[0] for _ in range(6)]
                self.assertEqual(len(set(pids[:5])), 1)
                self.assertNotEqual(pids[5], pids[4])
                w.close()


if __name__ == "__main__":
    unittest.main()
