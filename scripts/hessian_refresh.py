"""Recompute the formal errors of stored fits from the Hessian at the stored solution, without refitting.

    uv run scripts/hessian_refresh.py LIST.ecsv ROOT [-j 140] [--limit N]

joint_fit before 5e16bb4 took sqrt(|diag(cov)|), which hid negative variances (Hessian not positive definite, about
one fit in ten). For every ROOT/{fits,fits_wide}/{lin,quad}/<sid>_joint.ecsv of the sources in LIST, this rebuilds the
data model exactly as joint_fit does (same images, library, reference epoch), evaluates the same numerical Hessian of
chi2 at the stored parameters, and rewrites only the formal errors. An indefinite or singular Hessian
invalidates all of them. Back up the fit directories first. Repeating the command skips completed files,
including invalid Hessians. Missing images and processing failures give a non-zero exit status.
"""
import argparse
import os
import sys
import tempfile
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table

from fit_errors import formal_errors

VERSION = "refreshed_pd_v2"
HERE = Path(__file__).parent
SRC = None


def errors(target, tdir, fitfile):
    """formal errors at the stored solution, with joint_fit's Hessian (same steps, same chi2 profiling)."""
    global SRC
    if SRC is None:
        SRC = compile(open(HERE / "joint_fit.py").read().split("if a.start:")[0], "joint_fit", "exec")
    t = Table.read(fitfile)
    r = t[0]
    quad = "acc_ra*" in t.colnames
    argv = sys.argv
    sys.argv = ["joint_fit", str(target), str(tdir), "--start", "0", "0"] + (["--quad"] if quad else [])
    if "window_g" in t.colnames:
        sys.argv.append(f"--g={r['window_g']}")
    g = {"__file__": str(HERE / "joint_fit.py")}
    try:
        with open(os.devnull, "w") as dn, redirect_stdout(dn):
            exec(SRC, g)
    finally:
        sys.argv = argv
    names = ["dra*", "ddec", "mu_ra*", "mu_dec", "f"] + (["acc_ra*", "acc_dec"] if quad else [])
    q = np.array([r[n] for n in names], float)
    if len(t) != 1 or g["NW"] != r["n_win"] or not np.isclose(g["TREF"], r["tref"], rtol=0, atol=1e-8):
        raise ValueError("stored fit does not match the image windows or epoch")
    e, er, epa = formal_errors(g["chi2"], q, float(r["chi2"]), float(r["dof"]))
    return t, dict(zip(["e_" + n for n in names], e)) | {"e_rho": er, "e_pa": epa}


def one(job):
    target, tdir, fitfile = job
    try:
        t, new = errors(target, tdir, fitfile)
        for k, v in new.items():
            t[k][0] = v
        t.meta["hessian"] = VERSION
        with tempfile.TemporaryDirectory(dir=fitfile.parent) as tmp:
            out = Path(tmp) / fitfile.name
            t.write(out)
            out.chmod(fitfile.stat().st_mode & 0o777)
            out.replace(fitfile)
    except Exception as ex:
        return fitfile, f"failed: {type(ex).__name__}: {ex}"
    return fitfile, "nan" if not np.all(np.isfinite(list(new.values()))) else "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("root"); ap.add_argument("-j", type=int, default=140)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from lsf import match_fits
    from site_plots import LIBRARIES
    root = Path(a.root)
    match_fits(root / "fits")
    lst = Table.read(a.list)
    jobs = []
    missing = 0
    for sid, g, tile in zip(lst["source_id"], lst["g"], lst["tile"]):
        img = root / "images" / str(tile) / f"{sid}.parquet"
        have_image = img.exists()
        lib = next(lib for gmax, lib in LIBRARIES if g < gmax)
        for sub in ("fits", "fits_wide"):
            for model in ("lin", "quad"):
                f = root / sub / model / f"{sid}_joint.ecsv"
                if f.exists() and VERSION not in f.read_text():
                    if have_image:
                        jobs.append((img, lib, f))
                    else:
                        missing += 1
                        if missing <= 10:
                            print(f"missing {img} for {f}", flush=True)
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} fit files to refresh", flush=True)
    n = {"ok": 0, "nan": 0, "failed": 0}
    with ProcessPoolExecutor(a.j) as ex:
        for k, (f, status) in enumerate(ex.map(one, jobs, chunksize=4)):
            n[status.split(":")[0]] += 1
            if status.startswith("failed"):
                print(f, status, flush=True)
            if (k + 1) % 5000 == 0:
                print(f"{k + 1}/{len(jobs)}: {n}", flush=True)
    print("done", n, "missing images for", missing, "fits", flush=True)
    if n["failed"] or missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
