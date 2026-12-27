"""Reproduce the release from stored fits or refit a seeded sample / both complete lists.

Run from the checkout or the unpacked code archive. See scripts/release_README.md.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("fullrun", "targets", "refit_wide_q", "gaia_pairs")
CONTROL = ("fullrun_control", "control_list", "control_wide_q", "gaia_pairs_control")
CAT = Path("data/catalogue")
RTOL, ATOL = 1e-6, 1e-7
POS_TOL = 0.1   # mas: refits on another processor may differ in the last digits; the catalogue errors are at least 1.3 mas per axis


def select(table, count, seed):
    if not 0 < count <= len(table):
        sys.exit(f"sample size must be in [1, {len(table)}]")
    ids = np.asarray(table["source_id"], np.int64)
    chosen = np.random.default_rng(seed).choice(np.sort(ids), count, replace=False)
    return table[np.isin(ids, chosen)]


def compare(reference, result, path, subset=None):
    """Compare every column. Keep Gaia identifiers as integers throughout."""
    ref, got = [x.set_index("source_id") for x in (reference, result)]
    if not ref.index.is_unique or not got.index.is_unique:
        sys.exit("duplicate source IDs")
    if subset is not None:
        ref = ref.loc[np.asarray(subset, np.int64)]
    if set(ref.columns) != set(got.columns):
        sys.exit(f"catalogue columns differ: {sorted(set(ref.columns) ^ set(got.columns))}")
    if not ref.index.symmetric_difference(got.index).empty:
        sys.exit(f"source IDs differ: {ref.index.symmetric_difference(got.index)[:10].tolist()}")
    got = got.reindex(ref.index)
    changed = pd.Series("", index=ref.index)
    counts = {}
    for key in ref:
        a, b = ref[key], got[key]
        if pd.api.types.is_float_dtype(a):
            left, right = a.to_numpy(float), b.to_numpy(float)
            if key in ("pa", "lin_pa", "quad_pa"):
                both = np.isfinite(left) & np.isfinite(right)
                right = right.copy()
                right[both] = left[both] + ((right[both] - left[both] + 180) % 360 - 180)
            match = np.isclose(left, right, rtol=RTOL, atol=ATOL, equal_nan=True)
        else:
            match = (a.eq(b).fillna(False) | (a.isna() & b.isna())).to_numpy(bool)
        if not match.all():
            counts[key] = int((~match).sum())
            changed.loc[~match] += key + " "
    keys = list(dict.fromkeys(["status", "cls", "model", "wide", "rho", "pa", "f", "q", *counts]))
    rows = changed.index if subset is not None else changed.index[changed != ""]
    report = pd.concat([changed.loc[rows].rename("differences"),
                        ref.loc[rows, keys].add_prefix("published_"),
                        got.loc[rows, keys].add_prefix("recomputed_")], axis=1)
    report.to_csv(path)
    # what matters: the same classes, and detected companions in the same place (either orientation)
    det = (ref.detected & got.detected).to_numpy(bool)
    x, y, u, v = (d[c].to_numpy(float)[det] for d in (ref, got) for c in ("dra", "ddec")) if "dra" in ref else [np.zeros(det.sum())] * 4
    shift = np.minimum(np.hypot(x - u, y - v), np.hypot(x + u, y + v))
    verdict = dict(stars=len(ref), same_class=int((ref.cls == got.cls).sum()), detected_in_both=int(det.sum()),
                   largest_shift_mas=round(float(shift.max()), 4) if det.any() else 0.0, shifted_more_than_tolerance=int((shift > POS_TOL).sum()),
                   same_motion_model=int((ref.model[det] == got.model[det]).sum()))
    verdict["agrees"] = verdict["same_class"] == len(ref) and not verdict["shifted_more_than_tolerance"]
    return dict(verdict=verdict, rows=len(ref), different=int((changed != "").sum()), columns=counts,
                detected=int(got.detected.sum()), published_detected=int(ref.detected.sum()))


def verify(archive, files):
    manifest = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in (archive / "SHA256SUMS").read_text().splitlines())}
    for name in files:
        with (archive / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != manifest.get(name):
                sys.exit(f"checksum failed for {name}")
    return {name: manifest[name] for name in files}


def unpack(archive, name, out, refit):
    print(f"Extracting {name}", flush=True)
    fits = name.startswith("fits_")
    with tarfile.open(archive / name, "r:zst", stream=fits) as tar:
        for member in tar:
            if fits and not member.name.endswith(("_joint.ecsv", ".failed", ".done", "/LSF")):
                continue
            if refit and "/fetched/" in member.name:
                continue  # these markers refer to the original image tree
            tar.extract(member, out, filter="data")


def run(script, *args):
    cmd = [sys.executable, f"scripts/{script}.py", *map(str, args)]
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True)


def refit(a, config):
    run_name, name, rule, _ = config
    root = Path("data") / run_name
    lists = Path("data/targets")
    lst = lists / f"{name}.ecsv"
    table = Table.read(lst)
    if a.sample:
        table = select(table, a.sample, a.seed)
        lst = lists / "sample.ecsv"
        table.write(lst)
    ids = np.asarray(table["source_id"], np.int64)
    images = a.images / run_name / "images"
    marks = root / "fetched"
    marks.mkdir(parents=True, exist_ok=True)
    tiles = set(map(str, table["tile"]))
    if a.fetch:
        if a.sample:
            os.environ.setdefault("DZA_PAUSE", "1")   # a handful of small reads
        run("full_run", "fetch", lst, root)
    else:
        if not images.is_dir():
            sys.exit(f"missing {images} (supply --images DATA or use --fetch)")
        (root / "images").symlink_to(images, target_is_directory=True)
        for tile in tiles:
            (marks / f"{tile}.done").touch()
    for tile in tiles:
        if not (marks / f"{tile}.done").exists():
            sys.exit(f"fetch incomplete for tile {tile}")
    for tile, sid in zip(table["tile"], ids):
        img = root / "images" / str(tile) / f"{sid}.parquet"
        if not img.is_file():
            sys.exit(f"missing epoch image {img}")
    run("full_run", "fit", lst, root, "-j", a.j)
    for model, suffix in (("lin", ""), ("quad", "_quad")):
        wide = Table.read(lists / f"{rule}{suffix}.ecsv")
        wide = wide[np.isin(wide["source_id"], ids)]
        if len(wide):
            path = lists / f"{name}_selected_{model}.ecsv"
            wide.write(path)
            run("full_run", "fit", path, root, "-j", a.j, "--models", model,
                "--fits", "fits_wide", "--extra=--wide")
    if a.sample:
        run("ingest", lst, root, CAT / "fullrun.parquet", "--wide", "fits_wide", lists / f"{rule}.ecsv")
    return ids


def gallery(result, path):
    run("site_plots", CAT / "fullrun.parquet", "data/fullrun", "plots", "-j", 1, "--webp")
    pages = []
    for r in result.itertuples():
        image = Path("plots") / f"{r.source_id}.webp"
        if r.status == "ok" and not image.is_file():
            sys.exit(f"missing residual map for {r.source_id}")
        pages.append(f"<h2>{r.source_id} &nbsp; {r.cls}</h2>")
        if image.is_file():
            pages.append(f'<img width="100%" loading="lazy" src="{image}" alt="Residuals for {r.source_id}">')
    path.write_text('<!doctype html><meta charset="utf-8"><title>Sample residuals</title>'
                    '<style>body{max-width:1100px;margin:auto;font:16px sans-serif}</style>'
                    '<h1>Sample residuals</h1><a href="fullrun.csv">Compare with the release</a>' + "\n".join(pages))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paper", action="store_true", help="rebuild both catalogues and paper from archived fits")
    mode.add_argument("--sample", type=int, metavar="N", help="refit N random targets and plot residuals")
    mode.add_argument("--all", action="store_true", help="refit both lists, then rebuild the paper")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("-j", type=int, default=1, help="parallel fits (default 1)")
    parser.add_argument("--archive", type=Path, help="release directory containing SHA256SUMS")
    parser.add_argument("--out", type=Path, help="new directory for this run")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--images", type=Path, help="data directory containing fullrun/images and fullrun_control/images")
    source.add_argument("--fetch", action="store_true", help="download the epoch images into the new run (our mirror, else DZA)")
    parser.add_argument("--dry-run", action="store_true", help="verify input checksums and print plan only")
    a = parser.parse_args()
    if a.j < 1 or a.seed < 0 or (a.sample is not None and a.sample < 1):
        parser.error("use positive sizes and a nonnegative seed")
    if a.paper and (a.fetch or a.images):
        parser.error("--paper uses stored fits only")
    a.images = (a.images or ROOT / "data").resolve()
    default = ROOT.parent if (ROOT.parent / "SHA256SUMS").exists() else ROOT / "data/release/archive"
    archive = (a.archive or default).resolve()
    name = f"sample-{a.sample}-{a.seed}" if a.sample else "paper" if a.paper else "all"
    out = (a.out or ROOT / "data/reproduced" / name).resolve()
    configs = [TARGETS] if a.sample else [TARGETS, CONTROL]
    files = ["inputs.tar.zst", *(f"catalogue/{c[3]}.parquet" for c in configs)]
    if not a.sample:
        files += ["validation.tar.zst", "catalogue/results_numbers.json", "catalogue/q_validate.json"]
    if a.paper:
        files += ["fits_targets.tar.zst", "fits_control.tar.zst"]
    else:
        files += [f"lsf/gaia_dr4_empirical_lsf_v2_{lib}.fits" for lib in ("bright", "faint")]
    if a.sample:
        files += ["catalogue/qmap.npz"]
    if (archive / "lsf/gaia_dr4_empirical_lsf_bright.fits").exists():
        sys.exit(f"{archive} is the first release (LSF v1). Reproduce it with its own code: code.tar.zst in the archive, or git tag v1.")
    print(f"{name} from {archive} -> {out}", flush=True)
    missing = [f for f in ["SHA256SUMS", *files] if not (archive / f).is_file()]
    if missing:
        sys.exit("missing release files: " + ", ".join(missing))
    sums = verify(archive, files)
    print("Verified", *files, flush=True)
    if not a.paper:
        print("Images:", "download from our mirror, else from DZA" if a.fetch else a.images, f"({a.j} workers)")
    if a.dry_run:
        return
    if not a.paper and not a.fetch:
        for root, *_ in configs:
            if not (a.images / root / "images").is_dir():
                sys.exit(f"missing {a.images / root / 'images'} (supply --images DATA or use --fetch)")
    if not a.sample and not shutil.which("latexmk"):
        sys.exit("Install latexmk and the LaTeX packages used by the paper first.")
    if out.exists() or any(out.is_relative_to(ROOT / p) for p in ("scripts", "paper", "selections")):
        sys.exit("choose a new output directory outside scripts, paper and selections")
    out.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.aux", "*.bbl", "*.blg", "*.fdb_latexmk",
                                    "*.fls", "*.log", "*.out", "*.synctex.gz", "gaia_pairs.pdf")
    for tree in ("scripts", "selections", "paper"):
        shutil.copytree(ROOT / tree, out / tree, ignore=ignore)
    # The isolated run excludes caches. Carry over only the accelerator built for this source and host.
    backend = "stored" if a.paper else "numpy"
    if not a.paper:
        import fit_native
        if fit_native.load() is not None:
            lib = fit_native.library_path()
            target = out / lib.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(lib, target)
            backend = "native"
    for f in ("uv.lock", "pyproject.toml"):
        shutil.copy2(ROOT / f, out / f)
    os.chdir(out)
    code = hashlib.sha256()
    for f in sorted([*Path("scripts").glob("*.py"), *Path("scripts").glob("*.c"), *Path("selections").glob("*.ecsv"),
                     *Path("paper").glob("gaia_pairs.*"), Path("pyproject.toml"), Path("uv.lock")]):
        code.update(str(f).encode() + b"\0" + f.read_bytes())
    version = code.hexdigest()
    Path("run.json").write_text(json.dumps(dict(arguments=vars(a), inputs=sums, code=version, python=sys.version,
                                                fit_backend=backend, rtol=RTOL, atol=ATOL), indent=2, default=str))
    os.environ.update(GAIA_CODE_VERSION=version, GAIA_OFFLINE="1", UV_OFFLINE="1", UV_NO_SYNC="1",
                      UV_PROJECT_ENVIRONMENT=sys.prefix, GAIA_RELEASE_LSF=str(archive / "lsf"))
    for f in files:
        if f.endswith(".tar.zst"):
            unpack(archive, f, out, not a.paper)
    CAT.mkdir(exist_ok=True)
    reference = archive / "catalogue"
    subset = None
    if a.sample:
        shutil.copy2(reference / "qmap.npz", CAT)
    if not a.paper:
        for config in configs:
            ids = refit(a, config)
            if a.sample:
                subset = ids
    if not a.sample:
        run("finalize")
        run("q_validate")
    summary = {}
    for root, _, _, published in configs:
        result = pd.read_parquet(CAT / ("fullrun.parquet" if root == "fullrun" else "control.parquet"))
        summary[root] = compare(pd.read_parquet(reference / f"{published}.parquet"), result, f"{root}.csv", subset)
    if not a.sample:
        for filename in ("results_numbers.json", "q_validate.json"):
            summary[filename] = json.loads((CAT / filename).read_text()) == json.loads((reference / filename).read_text())
    report = json.dumps(summary, indent=2)
    Path("comparison.json").write_text(report)
    for root, d in summary.items():
        if isinstance(d, bool):
            print(f"{root}: {'identical' if d else 'DIFFERENT'}", flush=True)
            continue
        v = d["verdict"]
        print(f"\n{root}: {v['same_class']} of {v['stars']} stars have the published class. {v['detected_in_both']} are detected in both; their companions "
              f"move by at most {v['largest_shift_mas']} mas ({v['shifted_more_than_tolerance']} by more than {POS_TOL}).")
        print("  Every column is identical." if not d["different"] else
              f"  {d['different']} stars differ beyond a part in a million in some column, see comparison.json and {root}.csv"
              + ("" if a.paper else " (expected in refits: last digits, and the pair parameters of stars without a detection mean nothing)"), flush=True)
    if a.sample:
        gallery(result, Path("index.html"))
    # from the saved fits everything must be identical; refits must agree in what matters
    bad = [k for k, v in summary.items() if v is False or (isinstance(v, dict) and (v["different"] if a.paper else not v["verdict"]["agrees"]))]
    if a.all:
        bad = [k for k in bad if not k.endswith(".json")]
    if bad:
        sys.exit(f"DIFFERS from the release: {', '.join(bad)}. See {out}/comparison.json and the CSV files.")
    print(f"\nREPRODUCED. Details in {out}", flush=True)


if __name__ == "__main__":
    main()
