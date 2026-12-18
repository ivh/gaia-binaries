"""All network access of the pipeline, in one place: run once, then everything else works on local files
(scripts/finalize.py). Each step is skipped when its output exists (--force STEP to redo one).
To check our results, use the released input files instead of running this: it puts load on the Gaia archive and
the DZA mirror.

    uv run scripts/fetch_inputs.py [--control] [--images] [--dry-run] [--force STEP ...]

Steps (output):
  targets      ESA TAP, all_source_astrometry         data/targets/targets.ecsv          (target_list.py query, build)
  control      ESA TAP, gaia_source + astrometry      data/targets/control_list.ecsv     (target_list.py control, control_stats.py prepare)
  lpv          ESA TAP, vari_long_period_variable     data/xmatch/lpv.parquet            (fetch_lpv.py)
  nss          ESA TAP, nss_two_body_orbit etc.       data/xmatch/nss_orbit.parquet, nss_acceleration.parquet, data/xmatch_control/ (xmatch_nss.py)
  colours      ESA/ARI TAP, gaia_source bp_rp         data/colours.ecsv                  (fill_colours.py; the fits need it)
  astrometry   ESA/ARI TAP, gaia_source               data/astrometry.parquet            (fill_astrometry.py)
  soar         VizieR, SOAR speckle tables, HIP2      data/soar/*.tsv                    (soar.py fetch; soar.py then writes selections/soar*.ecsv)
  images       DZA mirror, EpochImage                 data/fullrun/images, data/fullrun_control/images (full_run.py fetch; ~0.6 TB)
Not covered: the other validation sets in selections/ (template libraries, nulls, ORB6/WDS, DR4 resolved pairs), which
come with their own scripts and are released as files.
"""
import argparse
import subprocess
import sys
from pathlib import Path

DRY = False


def uv(*args):
    print("+ uv run", " ".join(args), flush=True)
    if not DRY:
        subprocess.run(["nice", "uv", "run", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", action="store_true", help="also the 1 %% control sample")
    ap.add_argument("--images", action="store_true", help="also the epoch images from DZA (days, ~0.6 TB)")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--force", nargs="*", default=[])
    a = ap.parse_args()
    global DRY
    DRY = a.dry_run
    need = lambda step, *paths: step in a.force or not all(Path(p).exists() for p in paths)
    T, C = "data/targets/targets.ecsv", "data/targets/control_list.ecsv"

    if need("targets", T):
        uv("scripts/target_list.py", "query"); uv("scripts/target_list.py", "build")
    if a.control and need("control", C):
        if not Path("data/targets/control_1pc.ecsv").exists():
            uv("scripts/target_list.py", "control")
        uv("scripts/control_stats.py", "prepare")
    if need("lpv", "data/xmatch/lpv.parquet"):
        uv("scripts/fetch_lpv.py")
    if need("nss", "data/xmatch/nss_orbit.parquet", "data/xmatch/resolved_pair.parquet"):
        uv("scripts/xmatch_nss.py", T, "data/xmatch")
    if a.control and need("nss", "data/xmatch_control/nss_orbit.parquet", "data/xmatch_control/resolved_pair.parquet"):
        uv("scripts/xmatch_nss.py", C, "data/xmatch_control")
    if need("soar", "data/soar/soar155.tsv", "data/soar/soar158.tsv", "data/soar/hip2.tsv"):
        uv("scripts/soar.py", "fetch")
    lists = [T] + ([C] if a.control else [])
    # both only query sources missing from their cache, so a complete cache costs nothing
    uv("scripts/fill_colours.py", *lists)
    uv("scripts/fill_astrometry.py", *lists)
    if a.images:
        uv("scripts/full_run.py", "fetch", T, "data/fullrun")
        if a.control:
            uv("scripts/full_run.py", "fetch", C, "data/fullrun_control")


if __name__ == "__main__":
    sys.exit(main())
