"""Niced joint_fit processes, one per image (run) or one for many (Worker). Both models of an image share the seed scan."""
import json
import os
import subprocess
import sys
from pathlib import Path

from astropy.table import Table

import lsf

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def colours():
    """Parse the full ECSV once in the launcher. Missing colours follow the usual lookup in lsf."""
    if not lsf.COLOUR_CACHE.exists():
        return {}
    c = Table.read(lsf.COLOUR_CACHE)
    return {int(s): float(v) for s, v in zip(c["source_id"], c["bp_rp"])}


def arguments(img, library, dirs, extra, sid, cache):
    """arguments of joint_fit.py, and the log file"""
    primary = dirs["lin"] if "lin" in dirs else dirs["quad"]
    argv = [str(img), str(library), "--output-dir", str(primary)]
    if "lin" not in dirs:
        argv.append("--quad")
    elif "quad" in dirs:
        argv += ["--also-quad", str(dirs["quad"])]
    if sid in cache:
        # A small negative colour in scientific notation looks like an option to argparse.
        argv += [f"--cached-colour={sid},{cache[sid]}"]
    return argv + extra, primary / f"{img.stem}.log"


def command(script, node=None):
    cmd = ["nice", "-n", "10", sys.executable, str(Path(__file__).with_name(script))]
    if node is not None:
        # Bind CPUs only. Memory binding stalls allocations on nodes full of page cache.
        cmd = ["numactl", f"--cpunodebind={node}"] + cmd
    env = os.environ | {v: "1" for v in THREAD_VARS}
    env.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    return cmd, env


def run(img, library, dirs, extra, sid, cache, node=None):
    argv, path = arguments(img, library, dirs, extra, sid, cache)
    cmd, env = command("joint_fit.py", node)
    with path.open("w") as log:
        return subprocess.run(cmd + argv, stdout=log, stderr=subprocess.STDOUT, env=env).returncode


class Worker:
    """One process of fit_worker.py for many fits. A new one replaces it after LIFE fits (memory) or a crash, which fails only the fit at hand."""
    LIFE = 500

    def __init__(self, node=None):
        self.node, self.p, self.n = node, None, 0

    def run(self, img, library, dirs, extra, sid, cache):
        argv, log = arguments(img, library, dirs, extra, sid, cache)
        if self.p is None or self.n >= self.LIFE or self.p.poll() is not None:
            self.close()
            cmd, env = command("fit_worker.py", self.node)
            self.p, self.n = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env), 0
        self.n += 1
        try:
            self.p.stdin.write(json.dumps(dict(argv=argv, log=str(log))) + "\n")
            answer = self.p.stdout.readline()
        except BrokenPipeError:
            answer = ""
        return int(answer) if answer else self.p.wait() or 1

    def close(self):
        if self.p is not None:
            self.p.stdout.close()
            try:
                self.p.stdin.close()
            except BrokenPipeError:
                pass
            self.p.wait()
            self.p = None
