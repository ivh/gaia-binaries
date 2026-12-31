"""Tier-1 release archive: everything except the epoch images, enough to rebuild the catalogue, the figures and the
paper with scripts/finalize.py (no network access, no refitting). The epoch images are mirrored separately.

    uv run scripts/make_release.py [OUT_DIR] [--draft]      # --draft: also with uncommitted changes or a site of another catalogue, for tests

OUT_DIR (default paths.RELEASE) gets:
  catalogue/    gaia_pairs{,_control}.{parquet,csv.gz,fits}, qmap.npz, q_validate.json, results_numbers.json,
                control_stats.md, BUILD_INFO
  lsf/          the LSF libraries as FITS (scripts/export_lsf_v2.py; reader scripts/lsf_v2_release.py)
  inputs.tar.zst      target/control/rule lists, cross-matches, window counts, index of the DZA tiles, colours, astrometry, epoch RVs, the calibration,
                      validation and selection tables of data/, ORB6 and WDS copies
  validation.tar.zst  images of the stars from which the LSF was derived and of the calibration pairs, and the fits of all tests (validation_files)
  fits_targets.tar.zst, fits_control.tar.zst   all full-run fit results and logs (default and wide seeds), tile markers; made from PACKS, the archives in which
                      the fits came from the machines (neon.py pack), without unpacking them; kept if newer than these
  code.tar.zst        git archive of HEAD (scripts, selections, paper, site sources, session logs)
  README.md, SHA256SUMS
Stops unless html/ was built (build_site.py) from the catalogue in paths.CATALOGUE.
"""
import argparse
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
PACKS = ["data/fits_v2_default.tar.zst", "data/fits_v2_wide.tar.zst"]  # later ones hold fits that replace failures of the earlier

# Python's own zstd (3.14+), no external tool
ZOPT = {zstd.CompressionParameter.compression_level: 10, zstd.CompressionParameter.nb_workers: 8}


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
    """What the LSF was derived from, and the fits of the tests. The images of the nulls, red stars and injection hosts of selections/*_v2.ecsv are on our mirror."""
    root, new = Path("data/epoch_image"), Path("data/lsf_v2")
    paths = []
    for lib in ("templates_all", "templates_faint_all"):
        paths.append(str(root / f"{lib}_lsf.pkl"))
        for image in sorted((root / lib).iterdir()):
            image.resolve(strict=True)
            paths.append(str(image))
    tables = (".ecsv", ".csv", ".parquet", ".npz", ".txt")
    folders = [root / x for x in ("calib", "faint_orb6", "pilot", "nss_hosts", "nss_hosts_bright", "resolved_calib/images", "nss_orbit_test/parallax")]
    folders += [Path("data") / x for x in ("lsf_red", "dpac_check/images", "nss_orbits_v2", "early_v2/astrometry", "gate_test_v2", "variable_component/check/scan_v2")] + [new / "fits", new / "fits_clean"]
    for folder in folders:
        files = [f for f in files_under(folder, tables, exclude_dirs=("images",) if new in folder.parents else ())]
        if not files:
            raise SystemExit(f"missing validation data in {folder}")
        paths.extend(files)
    paths += [str(f) for f in sorted(new.iterdir()) if f.is_file()]
    paths += [str(root / x / "eval.ecsv") for x in ("inject_grid_v7", "faint_inject_v7", "inject_nss_faint", "inject_q_faint", "inject_q_bright")]  # completeness on the site
    paths += files_under("data/gained_refit", ("_joint.ecsv",))
    paths += [f"data/{x}/eval.parquet" for x in ("null_refit", "null_refit_pooled")]
    paths += [f"data/{x}" for x in ("dpac_check/stars.csv", "dpac_check/residuals.csv", "early_v2/all.ecsv", "early_v2/orbits.ecsv", "early_v2/soar.ecsv",
                                    "variable_component/eclipsing_gaia.csv", "variable_component/eclipses.csv", "variable_component/check/sample_v2.parquet")]
    return sorted(set(paths))


def fits_archives(out):
    """PACKS -> one archive per sample. Streams the members, a star refitted later replaces its failure."""
    names = {FITS: out / "fits_targets.tar.zst", f"{FITS}_control": out / "fits_control.tar.zst"}
    newest = max(Path(p).stat().st_mtime for p in PACKS)
    if all(n.exists() and n.stat().st_mtime > newest for n in names.values()):
        return
    done = set()
    for p in PACKS[1:]:
        with tarfile.open(p, "r|zst") as t:
            done |= {m.name for m in t if m.name.endswith("_joint.ecsv")}
    counts, tars = dict.fromkeys(names, 0), {k: tarfile.open(n.with_suffix(".part"), "w:zst", options=ZOPT) for k, n in names.items()}
    for p in PACKS:
        with tarfile.open(p, "r|zst") as t:
            for m in t:
                root = next((r for r in names if m.name.startswith(r + "/")), None)
                if root is None or not m.isfile() or (m.name.endswith(".failed") and m.name.replace(".failed", "_joint.ecsv") in done):
                    continue
                m.uid = m.gid = 0
                m.uname = m.gname = ""
                tars[root].addfile(m, t.extractfile(m))
                counts[root] += m.name.endswith("_joint.ecsv")
    for k, n in names.items():
        tars[k].close()
        n.with_suffix(".part").rename(n)
        print(f"{n.name}: {counts[k]} fits, {n.stat().st_size / 1e9:.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=RELEASE); ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip():
            raise SystemExit("commit first: the code archive is made from HEAD")
        check_site()
    except SystemExit as e:
        if not a.draft:
            raise
        print("DRAFT:", e)
    fits_archives(out)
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
    inputs += files_under("data/wds") + files_under("data/epoch_astrometry") + files_under("data/epoch_rv", (".csv",)) + files_under("data/soar", (".tsv",))
    # indexing a tile of the DZA mirror takes a minute, and a random sample needs about one tile per star
    inputs += [str(p) for p in sorted(Path("data/dza/index").glob("EpochImage-*.json"))] + ["data/dza/healpix-tiles-min-max-source-id.csv"]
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
    print(f"code {rev}; wrote {out}" + (" (DRAFT)" if a.draft else ""))


if __name__ == "__main__":
    main()
