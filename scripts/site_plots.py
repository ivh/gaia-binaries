"""Residual maps (scripts/pair_residuals.py) for the catalogue website, as data for the viewer in html/js/resid.js.

    uv run scripts/site_plots.py CATALOGUE.parquet ROOT OUTDIR [-j 4] [--code SCRIPTS_DIR] [--limit N] [--webp] [--redo | --redo-wide]

Writes OUTDIR/<sid>.rmap for every fitted source whose epoch images exist under ROOT/images/<tile>/<sid>.parquet and that
has no map in OUTDIR yet (--redo: all, --redo-wide: also those with a fit from the wide refit, column wide; existing
files are replaced only once the new one is written). Each file holds the
single-star map and one pair map per model (lin, quad; each from fits_wide/ where the catalogue adopted the wide refit),
plus time, scan angle and CCD of every window. --code: run pair_residuals.py/joint_fit.py from another checkout (must
match the fitting code). Each of the -j worker processes renders many sources. The LSFs are the released libraries in
lsf/ of that checkout, v1 or v2 as recorded with the fits, unless GAIA_RELEASE_LSF is set (empty: the pickle caches). Fits older than their
library are counted and reported: they were probably made with another LSF. As a check of the inputs, the single-star
chi2 recomputed here must equal the fit's or, where the fit's warm start did better, exceed it. --webp: static images <sid>.webp of the
chosen model instead (pair_residuals.plot), for pages without the viewer (reproduce.py).

File format (gzip, little-endian): b"RMAP", uint32 n, n bytes of JSON header, zero padding to a multiple of 8, then the
arrays listed in header["arrays"] (name, numpy dtype, shape) back to back, each padded to 8 bytes. Maps are int8 codes
c (-128 = no data) of residual / window flux x = s sinh(c / 127 asinh(R / s)) with header["code"] = [s, R]: finer
steps near zero than a linear code, and a range well beyond the default colour limit header["vmax"].
"""
import argparse
import gc
import gzip
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from astropy.table import Table

LIBRARIES = [(11.0, "data/epoch_image/templates_all"), (99.0, "data/epoch_image/templates_faint_all")]
THREADS = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
# huge-page faults slow numpy down when RAM is full of page cache (as in fit_jobs.py)
THREADS["NUMPY_MADVISE_HUGEPAGE"] = "0"
RELEASE = {"templates_all": "bright", "templates_faint_all": "faint"}
PR = None


def fits_dir(row, model=None):
    """the fit the catalogue uses: wide-seed refit where ingest --wide adopted it (column wide)"""
    return "fits_wide" if (model or row.model) in str(getattr(row, "wide", "") or "").split(",") else "fits"


def library_file(lib):
    if directory := os.environ.get("GAIA_RELEASE_LSF"):
        v2 = Path(directory) / f"gaia_dr4_empirical_lsf_v2_{RELEASE[Path(lib).name]}.fits"
        return v2 if v2.exists() else Path(directory) / f"gaia_dr4_empirical_lsf_{RELEASE[Path(lib).name]}.fits"
    return Path(lib).with_name(Path(lib).name + "_lsf.pkl")


def start_worker(code):
    global PR
    os.nice(10)
    spec = importlib.util.spec_from_file_location("pair_residuals", Path(code) / "pair_residuals.py")
    PR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PR)


def encode(M, s, R):
    c = np.clip(np.round(127 * np.arcsinh(M / s) / np.arcsinh(R / s)), -127, 127)
    return np.where(np.isfinite(M), c, -128).astype(np.int8)


def pack(header, arrays):
    header = dict(header, arrays=[[k, a.dtype.str, list(a.shape)] for k, a in arrays.items()])
    h = json.dumps(header, separators=(",", ":")).encode()
    pad = lambda n: b"\0" * (-n % 8)
    raw = b"RMAP" + np.uint32(len(h)).astype("<u4").tobytes() + h + pad(8 + len(h))
    for a in arrays.values():
        raw += a.tobytes() + pad(a.nbytes)
    return gzip.compress(raw, 6, mtime=0)  # level 9: 9 % smaller, 20x slower


def rmap(img, fits, lib, chosen):
    """the .rmap bytes for the images IMG and the fit files FITS (model -> path)"""
    res = {m: Table.read(f)[0] for m, f in fits.items()}
    g = PR.setup(img, lib, res[chosen])
    M, mid = PR.residual_maps(g, res)
    wins = g["wins"]
    vmax = float(np.nanpercentile(np.abs(M["single"]), 98))
    s, R = vmax / 8, 4 * vmax
    # chi2_single per model as in the catalogue: per window the lower of cold profiling and a warm start from that
    # fit's solution; chi2_single_cold (always >= those) is what the maps were profiled with
    header = dict(version=1, nw=int(g["NW"]), x0=float(mid[0]), dx=float(mid[1] - mid[0]), vmax=vmax, code=[s, R],
                  chi2_single_cold=float(g["chi_single"]), chosen=chosen,
                  models=[dict(name=m, chi2=float(r["chi2"]), chi2_single=float(r["chi2_single"]), rho=float(r["rho"]),
                               pa=float(r["pa"]), f=float(r["f"]), wide="fits_wide" in str(fits[m])) for m, r in res.items()])
    arrays = dict(year=np.array([w["year"] for w in wins], "<f8"),
                  theta=np.array([w["theta"] for w in wins], "<f4"),
                  tid=np.array([w["tid"] for w in wins], "<i8"),
                  fov=np.array([w["fov"] for w in wins], "u1"), row=np.array([w["row"] for w in wins], "u1"),
                  strip=np.array([w["strip"] for w in wins], "u1"), gate=np.array([w["gate"] for w in wins], "i1"))
    arrays.update({f"map_{k}": encode(v, s, R) for k, v in M.items()})
    return pack(header, arrays), header["chi2_single_cold"] / float(res[chosen]["chi2_single"]) - 1


def render(row, root, out, redo_wide=False, webp=False, redo=False):
    sid = int(row.source_id)
    img = root / "images" / row.tile / f"{sid}.parquet"
    dst = out / f"{sid}.{'webp' if webp else 'rmap'}"
    wide = bool(str(getattr(row, "wide", "") or ""))
    if not img.exists() or (dst.exists() and not redo and not (redo_wide and wide)):
        return None
    lib = next(lib for gmax, lib in LIBRARIES if row.g < gmax)
    fits = {m: root / fits_dir(row, m) / m / f"{sid}_joint.ecsv" for m in ("lin", "quad")}
    fits = {m: f for m, f in fits.items() if f.exists() or m == row.model}
    if webp:
        fits = {row.model: fits[row.model]}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            stale = any(f.stat().st_mtime < library_file(lib).stat().st_mtime for f in fits.values())
            (tmp / img.name).symlink_to(img.resolve())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if webp:
                    from PIL import Image
                    shutil.copy(fits[row.model], tmp / f"{sid}_joint.ecsv")
                    PR.plot(str(tmp / img.name), lib, tmp / "map.png")
                    buf = io.BytesIO()
                    Image.open(tmp / "map.png").save(buf, "WEBP", quality=80, method=6)
                    data, rel = buf.getvalue(), np.nan
                else:
                    data, rel = rmap(tmp / img.name, fits, lib, row.model)
        except Exception as e:
            return sid, "failed", f"{type(e).__name__}: {e}", False, np.nan
        finally:
            gc.collect()  # the data model of a star refers to itself: memory grew to 1.2 GB per worker
        part = dst.with_suffix(".part")
        part.write_bytes(data)
        part.replace(dst)
        return sid, len(data), stale, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalogue"); ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("-j", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--code", default=str(Path(__file__).parent))
    ap.add_argument("--redo-wide", action="store_true", help="re-render sources with a fit from the wide refit")
    ap.add_argument("--webp", action="store_true", help="static images of the chosen model instead of viewer data")
    ap.add_argument("--redo", action="store_true", help="re-render all sources, replacing existing files")
    a = ap.parse_args()
    cat = pd.read_parquet(a.catalogue, columns=["source_id", "tile", "g", "model", "status", "wide"])
    cat = cat[cat.status == "ok"]
    if a.limit:
        cat = cat.head(a.limit)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    root, code = Path(a.root), Path(a.code).resolve()
    # workers inherit the environment: one BLAS thread each, and the same LSFs as the fits
    os.environ.update(THREADS)
    from lsf import match_fits  # not at the top: the workers import lsf from --code
    match_fits(root / "fits", code.parent / "lsf")
    print("LSF:", os.environ["GAIA_RELEASE_LSF"] or "pickle caches", flush=True)
    rows = [SimpleNamespace(**r) for r in cat.to_dict("records")]
    res = []
    with ProcessPoolExecutor(a.j, initializer=start_worker, initargs=(code,), max_tasks_per_child=2000) as ex:
        for r in ex.map(render, rows, [root] * len(rows), [out] * len(rows), [a.redo_wide] * len(rows),
                           [a.webp] * len(rows), [a.redo] * len(rows), chunksize=8):
            if r:
                res.append(r)
                if len(res) % 10000 == 0:
                    print(f"{len(res)} maps", flush=True)
    ok = [r for r in res if r[1] != "failed"]
    for r in res:
        if r[1] == "failed":
            print("failed", r[0], r[2])
    if ok:
        print(f"{len(ok)} maps, {sum(r[1] for r in ok) / len(ok) / 1e3:.0f} kB per source")
        # recomputed (cold) single-star chi2 vs the fit's: never lower (the fit takes the better of cold and warm per window),
        # median ~1e-8 above; wrong images, LSF or colours give offsets of either sign
        rel = np.array([r[3] for r in ok if np.isfinite(r[3])])
        if len(rel):
            low = np.sum(rel < -1e-9)
            print(f"chi2_single recomputed / fit - 1: median {np.median(rel):.1e}, max {rel.max():.1e}, {low} below -1e-9"
                  + ("  <- inputs differ from the fits'" if low or np.median(rel) > 1e-5 else ""))
    stale = [r[0] for r in ok if r[2]]
    if stale:
        print(f"WARNING: {len(stale)} maps from fits older than their LSF library (e.g. {', '.join(map(str, stale[:5]))}): "
              "refit them, or check that the library file was not just rewritten", flush=True)


if __name__ == "__main__":
    main()
