"""Residual maps (scripts/pair_residuals.py, chosen model) for the catalogue website, as WebP.

    uv run scripts/site_plots.py CATALOGUE.parquet ROOT OUTDIR [-j 4] [--code SCRIPTS_DIR] [--limit N]

Renders every fitted source whose epoch images exist under ROOT/images/<tile>/<sid>.parquet and that has no plot
in OUTDIR yet (--redo-wide: also those whose chosen fit came from the wide refit, column wide). --code: run pair_residuals.py/joint_fit.py from another checkout (must match the fitting code).
Each of the -j worker processes renders many sources. The LSFs are the released libraries in lsf/ of that checkout,
as for the fits, unless GAIA_RELEASE_LSF is set (empty: the pickle caches). Fits older than their library are counted
and reported: they were probably made with another LSF.
"""
import argparse
import importlib.util
import io
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

LIBRARIES = [(11.0, "data/epoch_image/templates_all"), (99.0, "data/epoch_image/templates_faint_all")]
THREADS = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
RELEASE = {"templates_all": "bright", "templates_faint_all": "faint"}
PR = None


def fits_dir(row):
    """the fit the catalogue chose: wide-seed refit where ingest --wide adopted it (column wide)"""
    return "fits_wide" if row.model in str(getattr(row, "wide", "") or "").split(",") else "fits"


def library_file(lib):
    if directory := os.environ.get("GAIA_RELEASE_LSF"):
        return Path(directory) / f"gaia_dr4_empirical_lsf_{RELEASE[Path(lib).name]}.fits"
    return Path(lib).with_name(Path(lib).name + "_lsf.pkl")


def start_worker(code):
    global PR
    os.nice(10)
    spec = importlib.util.spec_from_file_location("pair_residuals", Path(code) / "pair_residuals.py")
    PR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PR)


def render(row, root, out, redo_wide=False):
    sid = int(row.source_id)
    img = root / "images" / row.tile / f"{sid}.parquet"
    dst = out / f"{sid}.webp"
    if not img.exists() or (dst.exists() and not (redo_wide and fits_dir(row) == "fits_wide")):
        return None
    lib = next(lib for gmax, lib in LIBRARIES if row.g < gmax)
    fit = root / fits_dir(row) / row.model / f"{sid}_joint.ecsv"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        png = tmp / f"{sid}_pairresid.png"
        try:
            stale = fit.stat().st_mtime < library_file(lib).stat().st_mtime
            (tmp / img.name).symlink_to(img.resolve())
            shutil.copy(fit, tmp / fit.name)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                PR.plot(str(tmp / img.name), lib, png)
        except Exception as e:
            return sid, "failed", f"{type(e).__name__}: {e}", False
        Image.open(png).save(dst, "WEBP", quality=80, method=6)
        return sid, png.stat().st_size, dst.stat().st_size, stale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalogue"); ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("-j", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--code", default=str(Path(__file__).parent))
    ap.add_argument("--redo-wide", action="store_true", help="re-render sources whose chosen fit is a wide refit")
    a = ap.parse_args()
    cat = pd.read_parquet(a.catalogue, columns=["source_id", "tile", "g", "model", "status", "wide"])
    cat = cat[cat.status == "ok"]
    if a.limit:
        cat = cat.head(a.limit)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root, code = Path(a.root), Path(a.code).resolve()
    # workers inherit the environment: one BLAS thread each, and the same LSFs as the fits
    os.environ.update(THREADS)
    os.environ.setdefault("GAIA_RELEASE_LSF", str(code.parent / "lsf"))
    print("LSF:", os.environ["GAIA_RELEASE_LSF"] or "pickle caches", flush=True)
    rows = [SimpleNamespace(**r) for r in cat.to_dict("records")]
    res = []
    with ProcessPoolExecutor(a.j, initializer=start_worker, initargs=(code,), max_tasks_per_child=2000) as ex:
        for r in ex.map(render, rows, [root] * len(rows), [out] * len(rows), [a.redo_wide] * len(rows), chunksize=8):
            if r:
                res.append(r)
                if len(res) % 10000 == 0:
                    print(f"{len(res)} maps", flush=True)
    ok = [r for r in res if r[1] != "failed"]
    for r in res:
        if r[1] == "failed":
            print("failed", r[0], r[2])
    if ok:
        png, webp = sum(r[1] for r in ok), sum(r[2] for r in ok)
        print(f"{len(ok)} plots: PNG {png / len(ok) / 1e3:.0f} kB, WebP {webp / len(ok) / 1e3:.0f} kB per plot")
    stale = [r[0] for r in ok if r[3]]
    if stale:
        print(f"WARNING: {len(stale)} maps from fits older than their LSF library (e.g. {', '.join(map(str, stale[:5]))}): "
              "refit them, or check that the library file was not just rewritten", flush=True)


if __name__ == "__main__":
    main()
