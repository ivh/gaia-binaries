"""Blind injection-recovery grid: synthetic companions in real single-star windows, fitted from the seed stage.

    uv run scripts/inject_grid.py HOSTS.ecsv HOST_DIR TRUTH_TDIR FIT_TDIR OUTDIR [-j 6] [--per-host N]
        [--rhos 25 40 ...] [--fs 0.1 0.3 ...] [-- extra joint_fit args]

Companions are drawn with the LSFs of TRUTH_TDIR and fitted with FIT_TDIR (which must not contain the hosts).
Grid: rho in RHOS x f in FS (cycled), random PA and random linear motion (0-15 mas/yr); plus one null per
host. Each job is fitted with the linear and the quadratic model (OUTDIR/lin, OUTDIR/quad).
Truth table: OUTDIR/truth.ecsv.
"""
import argparse
import itertools
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from astropy.table import Table

import fit_jobs

RHOS = [25, 40, 60, 90, 130]
FS = [0.1, 0.3, 0.6, 0.9]

ap = argparse.ArgumentParser()
ap.add_argument("hosts"); ap.add_argument("hostdir"); ap.add_argument("truth"); ap.add_argument("fit"); ap.add_argument("out")
ap.add_argument("-j", type=int, default=6); ap.add_argument("--per-host", type=int)
ap.add_argument("--rhos", type=float, nargs="+", default=RHOS); ap.add_argument("--fs", type=float, nargs="+", default=FS)
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]
out = Path(a.out)
rng = np.random.default_rng(2026)
grid = list(itertools.product(a.rhos, a.fs))
a.per_host = a.per_host or len(grid)

truth, jobs = [], []
for h in Table.read(a.hosts)["source_id"]:
    src = next(Path(a.hostdir).glob(f"{h}.*"))
    for k in range(a.per_host + 1):
        name = f"inj_{h}_{k:02d}"
        if k == a.per_host:
            par = None  # null: no injection
        else:
            rho, f = grid[k % len(grid)]
            pa = rng.uniform(0, 360); mu = rng.uniform(0, 15); mpa = rng.uniform(0, 360)
            par = (rho * np.sin(np.radians(pa)), rho * np.cos(np.radians(pa)),
                   mu * np.sin(np.radians(mpa)), mu * np.cos(np.radians(mpa)), f)
        truth.append(dict(name=name, host=int(h), rho=par and float(np.hypot(*par[:2])) or 0.0,
                          dra=par[0] if par else 0.0, ddec=par[1] if par else 0.0,
                          mura=par[2] if par else 0.0, mudec=par[3] if par else 0.0, f=par[4] if par else 0.0))
        dirs = {}
        for mode in ("lin", "quad"):
            d = out / mode
            d.mkdir(parents=True, exist_ok=True)
            link = d / f"{name}{src.suffix}"
            if not link.exists():
                link.symlink_to(src.resolve())
            if not (d / f"{name}_joint.ecsv").exists():
                dirs[mode] = d
        if dirs:
            args = extra.copy()
            if par:
                args += ["--inject"] + [f"{v:.3f}" for v in par] + [a.truth]
            img = next(iter(dirs.values())) / f"{name}{src.suffix}"
            jobs.append((img, a.fit, dirs, args, int(h)))
out.mkdir(parents=True, exist_ok=True)
Table(rows=truth).write(out / "truth.ecsv", overwrite=True)

cache = fit_jobs.colours() if jobs else {}
t0 = time.time()
failed = 0
with ThreadPoolExecutor(a.j) as pool:
    futures = [pool.submit(fit_jobs.run, *job, cache) for job in jobs]
    for done, future in enumerate(as_completed(futures), 1):
        failed += future.result() != 0
        if done % 24 == 0:
            print(f"{done}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)
if failed:
    raise SystemExit(f"{failed} injection jobs failed, see the fit logs")
print("all done")
