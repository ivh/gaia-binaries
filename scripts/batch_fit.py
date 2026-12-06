"""Run joint_fit.py on many sources in parallel (niced), skipping finished ones.

    uv run scripts/batch_fit.py INDIR TEMPLATE_DIR OUTDIR [-j 6] [--names table.ecsv] [-- extra joint_fit args]

INDIR holds <source_id>.csv/.parquet; results go to OUTDIR/<source_id>_joint.ecsv and .log.
--names: table with source_id and name columns (ORB6 names, passed as --orb6).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("indir"); ap.add_argument("tdir"); ap.add_argument("outdir")
ap.add_argument("-j", type=int, default=6); ap.add_argument("--names")
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]  # everything unknown goes to joint_fit.py
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
names = {}
if a.names:
    from astropy.table import Table
    t = Table.read(a.names)
    names = {str(s): str(n) for s, n in zip(t["source_id"], t["name"])}

jobs = []
for f in sorted(list(Path(a.indir).glob("*.csv")) + list(Path(a.indir).glob("*.parquet"))):
    sid = f.stem
    if (out / f"{sid}_joint.ecsv").exists():
        continue
    link = out / f.name
    if not link.exists():
        link.symlink_to(f.resolve())
    cmd = ["nice", "-n", "10", "uv", "run", str(Path(__file__).parent / "joint_fit.py"), str(link), a.tdir] + extra
    if sid in names:
        cmd += ["--orb6", names[sid]]
    jobs.append((sid, cmd))

running = []
t0 = time.time()
while jobs or running:
    while jobs and len(running) < a.j:
        sid, cmd = jobs.pop(0)
        running.append((sid, subprocess.Popen(cmd, stdout=open(out / f"{sid}.log", "w"), stderr=subprocess.STDOUT)))
    for sid, p in list(running):
        if p.poll() is not None:
            running.remove((sid, p))
            print(f"{'ok  ' if p.returncode == 0 else 'FAIL'} {sid}  ({time.time() - t0:.0f}s)", flush=True)
    time.sleep(2)
