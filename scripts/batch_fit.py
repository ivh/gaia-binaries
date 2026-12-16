"""Run joint_fit.py on many sources in parallel (niced), skipping finished ones.

    uv run scripts/batch_fit.py INDIR TEMPLATE_DIR OUTDIR [-j 6] [--names table.ecsv] [--also-quad QUAD_DIR] [-- extra joint_fit args]

INDIR holds <source_id>.csv/.parquet; results go to OUTDIR/<source_id>_joint.ecsv and .log.
--also-quad: fit both motion models, skipping completed results independently.
--names: table with source_id and name columns (ORB6 names, passed as --orb6).
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fit_jobs

ap = argparse.ArgumentParser()
ap.add_argument("indir"); ap.add_argument("tdir"); ap.add_argument("outdir")
ap.add_argument("-j", type=int, default=6); ap.add_argument("--names")
ap.add_argument("--also-quad", type=Path)
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]  # everything unknown goes to joint_fit.py
out = Path(a.outdir)
outputs = {"lin": out}
if "--quad" in extra:
    if a.also_quad:
        ap.error("choose either --quad or --also-quad")
    extra.remove("--quad")
    outputs = {"quad": out}
if a.also_quad:
    if a.also_quad.resolve() == out.resolve():
        ap.error("--also-quad needs a separate directory")
    outputs["quad"] = a.also_quad
for d in outputs.values():
    d.mkdir(parents=True, exist_ok=True)
names = {}
if a.names:
    from astropy.table import Table
    t = Table.read(a.names)
    names = {str(s): str(n) for s, n in zip(t["source_id"], t["name"])}

jobs = []
for f in sorted(list(Path(a.indir).glob("*.csv")) + list(Path(a.indir).glob("*.parquet"))):
    sid = f.stem
    dirs = {m: d for m, d in outputs.items() if not (d / f"{sid}_joint.ecsv").exists()}
    if not dirs:
        continue
    for d in dirs.values():
        link = d / f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    args = extra + (["--orb6", names[sid]] if sid in names else [])
    jobs.append((f, a.tdir, dirs, args, int(sid) if sid.isdecimal() else None))

cache = fit_jobs.colours() if jobs else {}
t0 = time.time()
with ThreadPoolExecutor(a.j) as pool:
    futures = {pool.submit(fit_jobs.run, *job, cache): job[0].stem for job in jobs}
    for future in as_completed(futures):
        print(f"{'ok  ' if future.result() == 0 else 'FAIL'} {futures[future]}  ({time.time() - t0:.0f}s)", flush=True)
