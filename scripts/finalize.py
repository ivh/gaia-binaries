"""Catalogue products from a finished (or partial) full run, from local files only (no network access): run
scripts/fetch_inputs.py first, or use the released input files.

    uv run scripts/finalize.py                 # main run: data/fullrun -> data/catalogue/fullrun.parquet
    uv run scripts/finalize.py --control       # also the 1 % control sample (data/fullrun_control)
    uv run scripts/finalize.py --keep-thresholds   # do not rebuild data/catalogue/qmap.npz
    uv run scripts/finalize.py --dry-run       # print the commands only
    uv run scripts/finalize.py --no-wide       # default fits only (else wide refits are adopted for the wide_list.py rule)

Steps: ingest -> qvalue -> ingest -> (control: ingest -> control_stats) -> classes_tree -> nss_orbit_summary -> paper_figs -> results_figs -> paper.
The site (site_plots, build_site) is left out: run it afterwards. Writes data/catalogue/BUILD_INFO.
"""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
from pathlib import Path

CAT = "data/catalogue/fullrun.parquet"
CTL = "data/catalogue/control.parquet"


DRY = False


def run(*cmd, cwd=None):
    print("+", (f"(cd {cwd}) " if cwd else "") + " ".join(cmd), flush=True)
    if not DRY:
        subprocess.run(list(cmd), check=True, cwd=cwd)


def uv(script, *args):
    run("nice", "uv", "run", f"scripts/{script}", *args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--keep-thresholds", action="store_true"); ap.add_argument("--no-paper", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--no-wide", action="store_true", help="ignore the wide-seed refits (default fits only)")
    a = ap.parse_args()
    global DRY
    DRY = a.dry_run
    commit = os.environ.get("GAIA_CODE_VERSION")
    dirty = False
    if not commit and shutil.which("git"):
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "scripts", "selections"], capture_output=True, text=True).stdout.strip()

    # wide-seed refits (scripts/wide_list.py; rule lists frozen from the default fits) replace the default fits
    WIDE = {"data/fullrun": "data/targets/refit_wide_q.ecsv", "data/fullrun_control": "data/targets/control_wide_q.ecsv"}

    def ingest(lst, root, out, xm):
        w = [] if a.no_wide or not Path(WIDE[root]).exists() else ["--wide", "fits_wide", WIDE[root]]
        uv("ingest.py", lst, root, out, "--xmatch", xm, *w)
    inputs = ["data/targets/targets.ecsv", "data/xmatch/gates.parquet", "data/xmatch/resolved_pair.parquet", "data/xmatch/nss_orbit.parquet", "data/xmatch/lpv.parquet", "data/colours.ecsv",
              "data/astrometry.parquet", "data/fullrun/fits"]
    if a.control:
        inputs += ["data/targets/control_list.ecsv", "data/xmatch_control/gates.parquet", "data/xmatch_control/resolved_pair.parquet", "data/xmatch_control/nss_orbit.parquet", "data/fullrun_control/fits"]
    missing = [p for p in inputs if not Path(p).exists()]
    if missing:
        sys.exit("missing local inputs (run scripts/fetch_inputs.py or use the released files): " + ", ".join(missing))
    ingest("data/targets/targets.ecsv", "data/fullrun", CAT, "data/xmatch")
    if not a.keep_thresholds:
        # selections/det_threshold.ecsv (the G-bin rule before the q-value) is frozen; it only fills thr_det
        uv("qvalue.py", CAT, "data/catalogue/qmap.npz")
        ingest("data/targets/targets.ecsv", "data/fullrun", CAT, "data/xmatch")
    if a.control:
        ingest("data/targets/control_list.ecsv", "data/fullrun_control", CTL, "data/xmatch_control")
        uv("control_stats.py", "analyse", CTL, "data/catalogue/control_stats.md")
    if not a.no_paper:
        uv("classes_tree.py", CAT, "paper/figs/classes_tree")
        uv("nss_orbit_summary.py", CAT)
        uv("paper_figs.py")
        if a.control or Path(CTL).exists():
            uv("results_figs.py", "--cat", CAT, "--ctl", CTL)
        if shutil.which("latexmk"):
            run("latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode", "gaia_pairs.tex", cwd="paper")
        else:
            run("uvx", "tecto", "-X", "compile", "gaia_pairs.tex", cwd="paper")
    info = [f"built {datetime.datetime.now().isoformat(timespec='minutes')}", f"code {commit}" + (" (uncommitted changes in scripts/ or selections/)" if dirty else ""),
            f"thresholds {'kept' if a.keep_thresholds else 'recalibrated'}", f"control {'yes' if a.control else 'no'}",
            f"wide refits {'ignored' if a.no_wide else 'adopted where rule lists exist'}"]
    if not DRY:
        Path("data/catalogue/BUILD_INFO").write_text("\n".join(info) + "\n")
    print("\n".join(info))


if __name__ == "__main__":
    sys.exit(main())
