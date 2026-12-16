"""One niced joint_fit process per image, sharing the seed scan when both models are due."""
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


def run(img, library, dirs, extra, sid, cache, node=None):
    primary = dirs["lin"] if "lin" in dirs else dirs["quad"]
    cmd = ["nice", "-n", "10", sys.executable, str(Path(__file__).with_name("joint_fit.py")),
           str(img), str(library), "--output-dir", str(primary)]
    if "lin" not in dirs:
        cmd.append("--quad")
    elif "quad" in dirs:
        cmd += ["--also-quad", str(dirs["quad"])]
    if sid in cache:
        # A small negative colour in scientific notation looks like an option to argparse.
        cmd += [f"--cached-colour={sid},{cache[sid]}"]
    if node is not None:
        # Bind CPUs only. Memory binding stalls allocations on nodes full of page cache.
        cmd = ["numactl", f"--cpunodebind={node}"] + cmd
    env = os.environ | {v: "1" for v in THREAD_VARS}
    env.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    with (primary / f"{img.stem}.log").open("w") as log:
        return subprocess.run(cmd + extra, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
