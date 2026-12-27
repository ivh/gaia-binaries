"""Catalogue products from a finished (or partial) full run, from local files only (no network access): run
scripts/fetch_inputs.py first, or use the released input files.

    uv run scripts/finalize.py [--out data/catalogue] [--root data/fullrun]
    uv run scripts/finalize.py --no-wide           # default fits only, for the wide lists (else wide refits are adopted for the wide_list.py rule)
    uv run scripts/finalize.py --keep-thresholds   # do not rebuild OUT/qmap.npz
    uv run scripts/finalize.py --dry-run           # print the commands only

ROOT holds the fits of the targets, ROOT_control those of the 1 % control sample, which also gives the low-RUWE nulls. An OUT that holds a published
catalogue is write-protected and refused. NSS nulls with a real companion are listed in data/targets/null_companions.ecsv; without that list the run stops
after the first ingest and says how to make it (--no-wide does without).
Steps: ingest both -> qvalue -> ingest both -> control_stats -> classes_tree -> nss_orbit_summary -> paper_figs -> results_figs -> paper.
The site (site_plots, build_site) is left out: run it afterwards. Writes OUT/BUILD_INFO.
"""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
from pathlib import Path

COMPANIONS = "data/targets/null_companions.ecsv"
DRY = False


def run(*cmd, cwd=None):
    print("+", (f"(cd {cwd}) " if cwd else "") + " ".join(cmd), flush=True)
    if not DRY:
        subprocess.run(list(cmd), check=True, cwd=cwd)


def uv(script, *args):
    run("nice", "uv", "run", f"scripts/{script}", *args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/catalogue"); ap.add_argument("--root", default="data/fullrun")
    ap.add_argument("--keep-thresholds", action="store_true"); ap.add_argument("--no-paper", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--no-wide", action="store_true", help="ignore the wide-seed refits (default fits only)")
    a = ap.parse_args()
    global DRY
    DRY = a.dry_run
    out, cat, ctl, qmap = Path(a.out), f"{a.out}/fullrun.parquet", f"{a.out}/control.parquet", f"{a.out}/qmap.npz"
    if any(Path(p).exists() and not os.access(p, os.W_OK) for p in (cat, ctl, qmap)):
        sys.exit(f"{out} holds a write-protected (published) catalogue: choose another --out")
    os.environ["GAIA_CATALOGUE"] = a.out  # the q map used by ingest and the figures
    commit = os.environ.get("GAIA_CODE_VERSION")
    dirty = False
    if not commit and shutil.which("git"):
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "scripts", "selections"], capture_output=True, text=True).stdout.strip()

    samples = [("data/targets/targets.ecsv", a.root, cat, "data/xmatch", "data/targets/refit_wide_q.ecsv"),
               ("data/targets/control_list.ecsv", f"{a.root}_control", ctl, "data/xmatch_control", "data/targets/control_wide_q.ecsv")]
    inputs = ["data/xmatch/lpv.parquet", "data/colours.ecsv", "data/astrometry.parquet"]
    for lst, root, _, xm, wide in samples:
        inputs += [lst, f"{root}/fits", *(f"{xm}/{x}.parquet" for x in ("gates", "resolved_pair", "nss_orbit"))] + ([] if a.no_wide else [wide])
    if missing := [p for p in inputs if not Path(p).exists()]:
        sys.exit("missing local inputs (run scripts/fetch_inputs.py or use the released files): " + ", ".join(missing))

    def ingest():
        for lst, root, dest, xm, wide in samples:
            # wide-seed refits (scripts/wide_list.py; rule lists frozen from the default fits) replace the default fits
            uv("ingest.py", lst, root, dest, "--xmatch", xm, *([] if a.no_wide else ["--wide", "fits_wide", wide]))
    if not DRY:
        out.mkdir(parents=True, exist_ok=True)
    ingest()
    if not a.keep_thresholds:
        if not a.no_wide and not Path(COMPANIONS).exists() and not DRY:
            sys.exit(f"{COMPANIONS} is missing. Run\n  uv run scripts/null_companions.py {cat} {ctl} {a.root} {COMPANIONS}\nand this script again.")
        uv("qvalue.py", cat, ctl, "none" if a.no_wide else COMPANIONS, qmap)
        ingest()
    uv("control_stats.py", "analyse", ctl, f"{a.out}/control_stats.md")
    if not a.no_paper:
        uv("classes_tree.py", cat, "paper/figs/classes_tree")
        uv("nss_orbit_summary.py", cat)
        uv("paper_figs.py")
        uv("results_figs.py", "--cat", cat, "--ctl", ctl)
        if shutil.which("latexmk"):
            run("latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode", "gaia_pairs.tex", cwd="paper")
        else:
            run("uvx", "tecto", "-X", "compile", "gaia_pairs.tex", cwd="paper")
    info = [f"built {datetime.datetime.now().isoformat(timespec='minutes')}", f"code {commit}" + (" (uncommitted changes in scripts/ or selections/)" if dirty else ""),
            f"thresholds {'kept' if a.keep_thresholds else 'recalibrated'}", f"wide refits {'ignored' if a.no_wide else 'adopted'}"]
    if not DRY:
        (out / "BUILD_INFO").write_text("\n".join(info) + "\n")
    print("\n".join(info))


if __name__ == "__main__":
    sys.exit(main())
