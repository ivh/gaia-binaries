"""Recompute the formal errors of stored fits from the Hessian at the stored solution, without refitting.

    uv run scripts/hessian_refresh.py LIST.ecsv ROOT [-j 140] [--limit N]

joint_fit before 5e16bb4 took sqrt(|diag(cov)|), which hid negative variances (Hessian not positive definite, about
one fit in ten). For every ROOT/{fits,fits_wide}/{lin,quad}/<sid>_joint.ecsv of the sources in LIST, this rebuilds the
data model exactly as joint_fit does (same images, library, reference epoch), evaluates the same numerical Hessian of
chi2 at the stored parameters, and rewrites the error columns: NaN where a variance is negative. Files are marked
(meta hessian = refreshed) and skipped when run again. Run make a backup of the fit directories first.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.table import Table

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
    g = {"__file__": str(HERE / "joint_fit.py")}
    try:
        with open(os.devnull, "w") as dn:
            so = sys.stdout; sys.stdout = dn
            try:
                exec(SRC, g)
            finally:
                sys.stdout = so
    finally:
        sys.argv = argv
    names = ["dra*", "ddec", "mu_ra*", "mu_dec", "f"] + (["acc_ra*", "acc_dec"] if quad else [])
    q = np.array([r[n] for n in names], float)
    chi2, npar = g["chi2"], g["npar"]
    h = np.array([1.0, 1.0, 0.5, 0.5, 0.01] + ([0.5, 0.5] if quad else []))
    H = np.zeros((npar, npar))
    for i_ in range(npar):
        for j_ in range(i_, npar):
            ei, ej = np.eye(npar)[i_] * h[i_], np.eye(npar)[j_] * h[j_]
            H[i_, j_] = H[j_, i_] = (chi2(q + ei + ej) - chi2(q + ei - ej) - chi2(q - ei + ej) + chi2(q - ei - ej)) / (4 * h[i_] * h[j_])
    cov = 2 * np.linalg.inv(H) * float(r["chi2"]) / float(r["dof"])
    dg = np.diag(cov)
    e = np.where(dg > 0, np.sqrt(np.abs(dg)), np.nan)
    rho = np.hypot(q[0], q[1])
    J = np.array([[q[0] / rho, q[1] / rho], [np.degrees(q[1] / rho**2), np.degrees(-q[0] / rho**2)]])
    dJ = np.diag(J @ cov[:2, :2] @ J.T)
    er, epa = np.where(dJ > 0, np.sqrt(np.abs(dJ)), np.nan)
    return t, dict(zip(["e_" + n for n in names], e)) | {"e_rho": er, "e_pa": epa}


def one(job):
    target, tdir, fitfile = job
    try:
        t, new = errors(target, tdir, fitfile)
    except Exception as ex:  # keep going; report
        return fitfile, f"failed: {type(ex).__name__}: {ex}"
    for k, v in new.items():
        if k in t.colnames:
            t[k] = [v]
    t.meta["hessian"] = "refreshed"
    t.write(fitfile, overwrite=True)
    return fitfile, "nan" if not np.all(np.isfinite(list(new.values()))) else "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("root"); ap.add_argument("-j", type=int, default=140)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from site_plots import LIBRARIES
    root = Path(a.root)
    lst = Table.read(a.list)
    jobs = []
    for sid, g, tile in zip(lst["source_id"], lst["g"], lst["tile"]):
        img = root / "images" / str(tile) / f"{sid}.parquet"
        if not img.exists():
            continue
        lib = next(lib for gmax, lib in LIBRARIES if g < gmax)
        for sub in ("fits", "fits_wide"):
            for model in ("lin", "quad"):
                f = root / sub / model / f"{sid}_joint.ecsv"
                if f.exists() and "hessian" not in f.read_text()[:4000]:
                    jobs.append((img, lib, f))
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
    print("done", n, flush=True)


if __name__ == "__main__":
    main()
