"""Tier-1 release archive: everything except the epoch images, enough to rebuild the catalogue, the figures and the
paper with scripts/finalize.py (no network access, no refitting). The epoch images are mirrored separately.

    uv run scripts/make_release.py --server [OUT_DIR]   # where the full run lives: fits_targets, fits_control
    uv run scripts/make_release.py --prepare [OUT_DIR]  # local files including validation, before server files arrive
    uv run scripts/make_release.py --local [OUT_DIR]    # complete release, after copying both server files into OUT_DIR

OUT_DIR (default paths.RELEASE) gets:
  catalogue/    gaia_pairs{,_control}.{parquet,csv.gz,fits}, qmap.npz, q_validate.json, results_numbers.json,
                control_stats.md, BUILD_INFO
  lsf/          the LSF libraries as FITS (scripts/export_lsf_v2.py; reader scripts/lsf_v2_release.py)
  planet_candidates/  the tested DR4 planet candidates and the orbits of the pairs among them (planet_candidates.py, candidate_orbits.py)
  inputs.tar.zst      target/control/rule lists, cross-matches, window counts, index of the DZA tiles, colours, astrometry, epoch RVs, the calibration,
                      validation and selection tables of data/, ORB6 and WDS copies
  validation.tar.zst  data/epoch_image: template images and LSF caches, null/calibration/injection fits (links resolved)
  fits_targets.tar.zst, fits_control.tar.zst   all full-run fit results and logs (default and wide seeds), tile markers
  code.tar.zst        git archive of HEAD (scripts, selections, paper, site sources, session logs)
  README.md, SHA256SUMS
--prepare and --local stop unless html/ was built (build_site.py) from the catalogue in paths.CATALOGUE.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import tarfile
from compression import zstd

import pandas as pd
from astropy.table import Table

from paths import CATALOGUE, CONTROL, FITS, LISTS, RELEASE, TARGETS

SAMPLES = [Path(CATALOGUE) / f for f in ("fullrun.parquet", "control.parquet")]

# Python's own zstd (3.14+): the conda zstd binary on the server is broken, and this needs no external tool
ZOPT = {zstd.CompressionParameter.compression_level: 10, zstd.CompressionParameter.nb_workers: 32}


def files_under(root, patterns=None, exclude_dirs=()):
    """regular files (links followed, broken links skipped) below root, as paths relative to the repo."""
    out = []
    for dp, dn, fn in os.walk(root, followlinks=True):
        dn[:] = [d for d in dn if d not in exclude_dirs]
        for f in fn:
            p = os.path.join(dp, f)
            if os.path.exists(p) and (patterns is None or any(f.endswith(x) for x in patterns)):
                out.append(p)
    return sorted(out)


def tar(out, paths, deref=True):
    """deref: store the targets of links; a file reached through several links (e.g. a host image linked once per
    injection) is stored once and the other names become hard links to it."""
    seen, nlink = {}, 0
    with tarfile.open(out, "w:zst", options=ZOPT, dereference=False) as t:
        for p in paths:
            if deref and os.path.islink(p):
                real = os.path.realpath(p)
                if real in seen:
                    ti = t.gettarinfo(real, arcname=p); ti.type = tarfile.LNKTYPE; ti.linkname = seen[real]; ti.size = 0
                    t.addfile(ti); nlink += 1
                    continue
                seen[real] = p
                ti = t.gettarinfo(real, arcname=p)
                with open(real, "rb") as fh:
                    t.addfile(ti, fh)
                continue
            t.add(p, recursive=False)
    print(f"{out.name}: {len(paths)} files ({nlink} stored as hard links), "
          f"{out.stat().st_size / 1e9:.2f} GB", flush=True)


def catalogue(out):
    d = out / "catalogue"; d.mkdir(parents=True, exist_ok=True)
    for src, name in zip(SAMPLES, ("gaia_pairs", "gaia_pairs_control")):
        c = pd.read_parquet(src)
        c = c[c["status"] != "unfetched"]
        c.to_parquet(d / f"{name}.parquet", index=False)
        c.to_csv(d / f"{name}.csv.gz", index=False, float_format="%.7g")
        t = Table.from_pandas(c)
        for col in t.colnames:  # FITS needs fixed-width strings and no object columns
            if t[col].dtype.kind == "O":
                t[col] = t[col].astype(str)
        t.write(d / f"{name}.fits", overwrite=True)
    for f in ("qmap.npz", "q_validate.json", "results_numbers.json", "control_stats.md", "BUILD_INFO"):
        shutil.copy(Path(CATALOGUE) / f, d / f)
    shutil.copytree("lsf/v2", out / "lsf", dirs_exist_ok=True)
    (out / "planet_candidates").mkdir(exist_ok=True)
    for f in ("candidates.ecsv", "orbits.ecsv", "companions.ecsv", "numbers.json", "orbit_numbers.json", "companion_numbers.json"):
        shutil.copy(Path("data/planet_candidates") / f, out / "planet_candidates" / f)


def file_md5(path):
    """as in build_site.py (not imported from there: it loads the q map on import)"""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_site(site=Path("html")):
    """the site's downloads must come from the catalogue being released (build_site.py records its md5)"""
    meta = site / "data" / "meta.json"
    have = json.loads(meta.read_text()).get("catalogue_md5") if meta.exists() else None
    want = dict(zip(("fullrun", "control"), map(file_md5, SAMPLES)))
    if have != want:
        raise SystemExit(f"{site} was not built from {CATALOGUE}/{{fullrun,control}}.parquet ({have} != {want}): "
                         f"run build_site.py {CATALOGUE}/fullrun.parquet, then rsync html/ to the web server")


def validation_files():
    # Keep historical experiments and superseded fits out of the release.
    root = Path("data/epoch_image")
    paths = []
    for lib in ("templates_all", "templates_faint_all", "templates_loo6", "templates_faint_loo"):
        paths.append(str(root / f"{lib}_lsf.pkl"))
        for image in sorted((root / lib).iterdir()):
            image.resolve(strict=True)
            paths.append(str(image))
    dirs = ["nss_hosts", "nss_hosts_bright", "nss_orbit_test", "pilot_wings_boot",
            "resolved_calib/images", "resolved_calib/lin", "resolved_calib/quad",
            "inject_grid_v7", "faint_inject_v7", "inject_wide_std", "inject_wide_wide",
            "inject_nss_faint", "inject_q_faint", "inject_q_bright"]
    for sample in ("calib", "pilot", "faint_orb6", "nssnull", "faint_nulls"):
        dirs.extend([sample, f"{sample}_v7_lin", f"{sample}_v7_quad"])
        if sample in ("calib", "pilot", "faint_orb6"):
            dirs.append(f"{sample}_v7_chosen")
    for folder in dirs:
        files = files_under(root / folder, (".ecsv", ".csv", ".parquet"))
        if not files:
            raise SystemExit(f"missing validation data in {folder}")
        paths.extend(files)
    paths.extend(str(root / "resolved_calib" / f) for f in ("targets.ecsv", "compare.ecsv"))
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=RELEASE)
    part = ap.add_mutually_exclusive_group(required=True)
    part.add_argument("--server", action="store_true"); part.add_argument("--local", action="store_true")
    part.add_argument("--prepare", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.server:
        for root, name in ((FITS, "fits_targets"), (f"{FITS}_control", "fits_control")):
            fl = files_under(f"{root}/fetched")
            for sub in ("fits", "fits_wide"):
                fl += files_under(f"{root}/{sub}", (".ecsv", ".failed", ".log", "/LSF"))
            if not any(f.endswith("_joint.ecsv") for f in fl):
                raise SystemExit(f"no fits in {root}")
            tar(out / f"{name}.tar.zst", fl, deref=False)
        return
    big = ["fits_targets", "fits_control"]
    if a.prepare:
        if any((out / f"{f}.tar.zst").exists() for f in big):
            raise SystemExit("use --local when server archives are present")
        big = []
    ZOPT[zstd.CompressionParameter.nb_workers] = 2
    if missing := [f for f in big if not (out / f"{f}.tar.zst").exists()]:
        raise SystemExit(f"run --server first and copy its files to {out}: {missing}")
    # the fits in the archive must not predate the ingest of the catalogue (later changes of classes or warnings do not matter)
    built = (Path(CATALOGUE) / "BUILD_INFO").read_text().split("built ", 1)[1].split()[0]
    made = datetime.datetime.fromisoformat(built).timestamp()
    if old := [f for f in big if (out / f"{f}.tar.zst").stat().st_mtime < made]:
        raise SystemExit(f"older than the catalogue build, run --server again: {old}")
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("commit first: the code archive is made from HEAD")
    check_site()
    # the packed caches must cover the catalogue (older copies have only part of the stars)
    cat = pd.concat([pd.read_parquet(f, columns=["source_id", "ra", "bp_rp"]) for f in SAMPLES])
    astro = pd.read_parquet("data/astrometry.parquet", columns=["source_id"])["source_id"]
    col = Table.read("data/colours.ecsv")["source_id"]
    for name, need, have in (("astrometry.parquet", cat["ra"].notna(), astro), ("colours.ecsv", cat["bp_rp"].notna(), col)):
        if n := int((~cat["source_id"][need].isin(have)).sum()):
            raise SystemExit(f"data/{name} lacks {n} stars of the catalogue: copy the complete file from where the catalogue was built")
    tar(out / "validation.tar.zst", validation_files())
    catalogue(out)

    inputs = [str(p) for p in sorted(Path("data").glob("*.ecsv"))] + ["data/orb6orbits.txt", "data/astrometry.parquet"]
    inputs += [TARGETS, CONTROL, "data/targets/control_1pc.ecsv"] + [str(p) for p in sorted(Path(LISTS).glob("*.ecsv"))]
    for d in ("data/xmatch", "data/xmatch_control"):
        inputs += [str(p) for p in sorted(Path(d).glob("*.parquet"))]
    inputs += files_under("data/wds") + files_under("data/epoch_astrometry") + files_under("data/epoch_rv", (".csv",))
    # indexing a tile of the DZA mirror takes a minute, and a random sample needs about one tile per star
    inputs += [str(p) for p in sorted(Path("data/dza/index").glob("EpochImage-*.json"))] + ["data/dza/healpix-tiles-min-max-source-id.csv"]
    inputs += files_under("data/gate_test", (".csv", "sample.parquet", "_joint.ecsv"), exclude_dirs=("local47",)) + [str(p) for p in sorted(Path("data/ac8").glob("*.csv"))]
    # DR4 orbits, saved tests and fits of the planet candidates (their images are on the DZA mirror)
    inputs += [str(p) for d in ("faint", "bright", "planet_candidates") for p in sorted(Path("data", d).glob("*.ecsv"))] + files_under("data/planet_candidates", (".json",)) + files_under("data/faint/candidate_fits", (".json",)) + files_under("data/faint/epoch_astrometry", (".parquet",))
    inputs += [f for d in ("null_fits", "red_fits") for f in files_under(f"data/faint/{d}", (".json",))]
    tar(out / "inputs.tar.zst", inputs)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    code = subprocess.run(["git", "archive", "--format=tar", "--prefix=gaia/", "HEAD"], capture_output=True, check=True).stdout
    with zstd.open(out / "code.tar.zst", "wb", options=ZOPT) as fh:
        fh.write(code)
    (out / "README.md").write_text(Path("scripts/release_README.md").read_text().replace("{REV}", rev))
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            sums.append(f"{h.hexdigest()}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"code {rev}; wrote {out}" + (" (partial, missing server fits)" if a.prepare else ""))


if __name__ == "__main__":
    main()
