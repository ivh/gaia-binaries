"""Catalogue products from a finished (or partial) full run, in the right order, with the code version recorded.

    uv run scripts/finalize.py                 # main run: data/fullrun -> data/catalogue/fullrun.parquet
    uv run scripts/finalize.py --control       # also the 1 % control sample (data/fullrun_control)
    uv run scripts/finalize.py --no-xmatch     # reuse the NSS cross-matches (they only need redoing for new fits)
    uv run scripts/finalize.py --keep-thresholds   # do not recalibrate selections/det_threshold.ecsv
    uv run scripts/finalize.py --dry-run       # print the commands only

Steps: ingest -> xmatch_nss -> ingest -> det_threshold -> ingest -> classes_tree -> paper_figs -> paper (tecto).
Control: control_list (once) -> ingest -> xmatch_nss -> ingest -> control_stats. The site (site_plots,
build_site) is left out: run it afterwards. Writes data/catalogue/BUILD_INFO.
"""
import argparse
import datetime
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
    ap.add_argument("--control", action="store_true"); ap.add_argument("--no-xmatch", action="store_true")
    ap.add_argument("--keep-thresholds", action="store_true"); ap.add_argument("--no-paper", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()
    global DRY
    DRY = a.dry_run
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "scripts", "selections"], capture_output=True, text=True).stdout.strip()

    ingest = lambda lst, root, out, xm: uv("ingest.py", lst, root, out, "--xmatch", xm)
    if not Path("data/xmatch/lpv.parquet").exists():
        uv("fetch_lpv.py")
    ingest("data/targets/targets.ecsv", "data/fullrun", CAT, "data/xmatch")
    if not a.no_xmatch:
        uv("xmatch_nss.py", CAT, "data/xmatch")
        ingest("data/targets/targets.ecsv", "data/fullrun", CAT, "data/xmatch")
    if not a.keep_thresholds:
        uv("det_threshold.py", CAT, "selections/det_threshold.ecsv")
        ingest("data/targets/targets.ecsv", "data/fullrun", CAT, "data/xmatch")
    if a.control:
        if not Path("data/targets/control_list.ecsv").exists():
            uv("control_stats.py", "prepare")
        ingest("data/targets/control_list.ecsv", "data/fullrun_control", CTL, "data/xmatch_control")
        if not a.no_xmatch:
            uv("xmatch_nss.py", CTL, "data/xmatch_control")
            ingest("data/targets/control_list.ecsv", "data/fullrun_control", CTL, "data/xmatch_control")
        uv("control_stats.py", "analyse", CTL, "data/catalogue/control_stats.md")
    if not a.no_paper:
        uv("classes_tree.py", CAT, "paper/figs/classes_tree")
        uv("paper_figs.py")
        run("uvx", "tecto", "-X", "compile", "gaia_pairs.tex", cwd="paper")
    info = [f"built {datetime.datetime.now().isoformat(timespec='minutes')}", f"code {commit}" + (" (uncommitted changes in scripts/ or selections/)" if dirty else ""),
            f"thresholds {'kept' if a.keep_thresholds else 'recalibrated'}", f"control {'yes' if a.control else 'no'}"]
    if not DRY:
        Path("data/catalogue/BUILD_INFO").write_text("\n".join(info) + "\n")
    print("\n".join(info))


if __name__ == "__main__":
    sys.exit(main())
