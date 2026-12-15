"""Residual maps (scripts/pair_residuals.py, chosen model) for the catalogue website, as WebP.

    uv run scripts/site_plots.py CATALOGUE.parquet ROOT OUTDIR [-j 4] [--code SCRIPTS_DIR] [--limit N]

Renders every fitted source whose epoch images exist under ROOT/images/<tile>/<sid>.parquet and that has no plot
in OUTDIR yet (--redo-wide: also those whose chosen fit came from the wide refit, column wide). --code: run pair_residuals.py/joint_fit.py from another checkout (must match the fitting code).
"""
import argparse
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

LIBRARIES = [(11.0, "data/epoch_image/templates_all"), (99.0, "data/epoch_image/templates_faint_all")]
ENV = os.environ | {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}



def fits_dir(row):
    """the fit the catalogue chose: wide-seed refit where ingest --wide adopted it (column wide)"""
    return "fits_wide" if row.model in str(getattr(row, "wide", "") or "").split(",") else "fits"

def render(row, root, out, code, redo_wide=False):
    sid = int(row.source_id)
    img = root / "images" / row.tile / f"{sid}.parquet"
    dst = out / f"{sid}.webp"
    if not img.exists() or (dst.exists() and not (redo_wide and fits_dir(row) == "fits_wide")):
        return None
    lib = next(lib for gmax, lib in LIBRARIES if row.g < gmax)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / img.name).symlink_to(img.resolve())
        shutil.copy(root / fits_dir(row) / row.model / f"{sid}_joint.ecsv", tmp / f"{sid}_joint.ecsv")
        r = subprocess.run(["nice", "-n", "10", "uv", "run", str(code / "pair_residuals.py"), str(tmp / img.name), lib],
                           capture_output=True, text=True, env=ENV)
        png = tmp / f"{sid}_pairresid.png"
        if not png.exists():
            return sid, "failed", r.stderr.strip().splitlines()[-1:] or [""]
        Image.open(png).save(dst, "WEBP", quality=80, method=6)
        return sid, png.stat().st_size, dst.stat().st_size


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
    root, code = Path(a.root), Path(a.code)
    with ThreadPoolExecutor(a.j) as ex:
        res = [r for r in ex.map(lambda r: render(r, root, out, code, a.redo_wide), cat.itertuples()) if r]
    ok = [r for r in res if r[1] != "failed"]
    for r in res:
        if r[1] == "failed":
            print("failed", r[0], r[2])
    if ok:
        png, webp = sum(r[1] for r in ok), sum(r[2] for r in ok)
        print(f"{len(ok)} plots: PNG {png / len(ok) / 1e3:.0f} kB, WebP {webp / len(ok) / 1e3:.0f} kB per plot")


if __name__ == "__main__":
    main()
