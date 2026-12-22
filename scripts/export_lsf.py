"""Export the empirical LSF libraries (pickled lsf.py caches) as self-describing FITS files for release.

    uv run scripts/export_lsf.py OUTDIR [--check TARGET.parquet ...]

One file per library (bright: templates_all, G < 11; faint: templates_faint_all, G 11-13), tabulated on the 0.5-mas grid
that joint_fit.py itself interpolates (-650..650 mas), so the released profiles are exactly what the fits used.
--check compares lsf_release.LSFLibrary with lsf.get_lsf for every window of the given sources.
"""
import argparse
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from lsf_release import LSFLibrary  # noqa: E402

LIBS = {"bright": ("data/epoch_image/templates_all_lsf.pkl", "G < 11", 7.5, 11.0),
        "faint": ("data/epoch_image/templates_faint_all_lsf.pkl", "11 <= G < 13", 11.0, 13.0)}
GS = 0.5
GRID = np.arange(-L.GRID_MAX, L.GRID_MAX + GS, GS)
README = """Empirical along-scan LSF of Gaia DR4 AF windows (2-D windows, G < 13), built from single template stars
in the public epoch images (Marquart 2026, arXiv:2612.32202). Two libraries: bright (templates G 7.5-11, for targets G < 11) and
faint (templates G 11-13, for targets G >= 11).

Each FITS file:
  primary header  noise model (NOISE_A, NOISE_B, SIGMA0), colour term (COL_C0, COL_MIN, COL_MAX, COL_CLIP), time-bin
                  edges (YEDGE0..), number of templates, provenance
  X               AL offset grid [mas], -650..650 in 0.5-mas steps (wing fits end at +-600 mas and taper to zero at +-650 mas)
  BASE            KIND = ccd (FOV, ROW, STRIP), strip (STRIP) or global; PROFILE on X
  CORR            additive corrections, KIND = gate (ID = gate group), time (ID = year bin), colour (ID = D)

LSF of a window = BASE[fov,row,strip] (else strip, else global) + CORR[gate, group(gate)] + CORR[time, bin(year)]
                  + (c - COL_C0) * CORR[colour, D],   c = BP-RP clipped to [COL_MIN - COL_CLIP, COL_MAX + COL_CLIP]
gate group: gates 1-5 -> 4, gates 6-7 -> 7, otherwise the gate id (0 = ungated). Gate ids >= 64 (flagged) are not
covered. year bin: number of YEDGE values below the epoch (decimal year from the transit id). Missing corrections are
zero. The profile is evaluated at x - x0 for samples at AL position x (local plane, mas) and window centre x0, and
scaled by the window flux; it is normalised so that the sum over samples spaced 58.9 mas is about 1.
Noise of a sample p in a window of flux F [e-]: sigma^2 = p + (NOISE_A p)^2 + (NOISE_B F)^2 + SIGMA0^2.
Transits before OBMT revolution 1317 (first decontamination, 2014-09-23) were excluded from the templates and should
not be fitted with this LSF.
Reader: lsf_release.py (numpy + astropy only).
"""


def tab(f):
    return np.asarray(f(GRID), float)


def export(name, out, commit):
    path, grange, g0, g1 = LIBS[name]
    d = pickle.loads(Path(path).read_bytes())
    if d["stamp"][2] != L.CACHE_VERSION:
        raise ValueError(f"{path}: rebuild the LSF cache before exporting")
    ccd, strip, glob, corr = d["lsfs"]
    A, B = d["noise"]
    h0 = fits.PrimaryHDU()
    hd = h0.header
    hd["LIBRARY"] = name; hd["GRANGE"] = grange; hd["TPL_G0"] = g0; hd["TPL_G1"] = g1
    hd["NTPL"] = (int(d["stamp"][0]), "template stars"); hd["STAMP"] = " ".join(map(str, d["stamp"][2:]))
    hd["NOISE_A"] = A; hd["NOISE_B"] = B; hd["SIGMA0"] = 5.0
    hd["COL_C0"] = corr[("colour", "c0")]; lo, hi = corr[("colour", "range")]
    hd["COL_MIN"] = lo; hd["COL_MAX"] = hi; hd["COL_CLIP"] = 0.2
    hd["NYEDGE"] = len(L.YEAR_EDGES)
    for i, e in enumerate(L.YEAR_EDGES):
        hd[f"YEDGE{i}"] = e
    hd["REV_MIN"] = (L.REV_MIN, "OBMT revolutions before this were excluded")
    hd["CODE"] = commit; hd["SAMPLE"] = (58.9, "AL sample size [mas]")
    for line in README.splitlines():
        hd.add_comment(line)
    rows = [("ccd", k[0], k[1], k[2], tab(v)) for k, v in sorted(ccd.items())]
    rows += [("strip", 0, 0, s, tab(v)) for s, v in sorted(strip.items())] + [("global", 0, 0, 0, tab(glob))]
    base = fits.BinTableHDU.from_columns([
        fits.Column("KIND", "6A", array=[r[0] for r in rows]), fits.Column("FOV", "I", array=[r[1] for r in rows]),
        fits.Column("ROW", "I", array=[r[2] for r in rows]), fits.Column("STRIP", "I", array=[r[3] for r in rows]),
        fits.Column("PROFILE", f"{len(GRID)}D", array=np.array([r[4] for r in rows]))], name="BASE")
    crow = [("gate" if k[0] == "gate" else "time" if k[0] == "year" else "colour", str(k[1]), tab(v))
            for k, v in sorted(corr.items(), key=str) if k[0] in ("gate", "year") or k == ("colour", "D")]
    cor = fits.BinTableHDU.from_columns([
        fits.Column("KIND", "6A", array=[r[0] for r in crow]), fits.Column("ID", "4A", array=[r[1] for r in crow]),
        fits.Column("PROFILE", f"{len(GRID)}D", array=np.array([r[2] for r in crow]))], name="CORR")
    fn = Path(out) / f"gaia_dr4_empirical_lsf_{name}.fits"
    fits.HDUList([h0, fits.ImageHDU(GRID, name="X"), base, cor]).writeto(fn, overwrite=True)
    print(f"{fn}: {len(rows)} base profiles, {len(crow)} corrections, A={A:.4f} B={B:.5f}, {fn.stat().st_size / 1e6:.1f} MB")
    return fn, d["lsfs"]


def check(fn, lsfs, targets):
    lib = LSFLibrary(fn)
    worst, n = 0.0, 0
    for t in targets:
        for w in L.read_windows(t):
            ref = L.get_lsf(lsfs, w)(GRID)
            got = lib.profile(w["fov"], w["row"], w["strip"], w["gate"], w["year"], w.get("bp_rp", np.nan))
            worst = max(worst, float(np.max(np.abs(got - ref)))); n += 1
    print(f"  check {Path(fn).name}: {n} windows, max |difference| {worst:.2e} (peak ~ {np.max(lsfs[2](GRID)):.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--check", nargs="*", default=[])
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "scripts/lsf.py", "scripts/export_lsf.py"]).returncode:
        commit += "-dirty"
    (Path(a.out) / "README.txt").write_text(README)
    for name in LIBS:
        fn, lsfs = export(name, a.out, commit)
        if a.check:
            check(fn, lsfs, [t for t in a.check])


if __name__ == "__main__":
    main()
