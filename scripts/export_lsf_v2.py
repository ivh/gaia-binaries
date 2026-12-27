"""Export a variant of the v2 LSF (scripts/lsf_v2.py) as self-contained FITS files, one per magnitude range, and check the reader.

    uv run scripts/export_lsf_v2.py VARIANT OUTDIR        # model fitted to all stars -> OUTDIR/gaia_dr4_empirical_lsf_v2_{bright,faint}.fits
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
import lsf_v2 as V  # noqa: E402
import lsf_v2_release as R  # noqa: E402

GRID = np.arange(-650, 650.5, 0.5)
variant, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
kinds = V.VARIANTS[variant]
z = np.clip((np.abs(GRID) - 540) / 60, 0, 1)
B = BSpline.design_matrix(np.clip(GRID, -599.999, 599.999), V.KX, 3).toarray() * ((1 - z) ** 2 * (1 + 2 * z))[:, None]
commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
s = V.singles()
for lib in ("bright", "faint"):
    m = V.V2(lib, variant, "all")
    b, parts = m.base, {}
    for fov in (1, 2):
        for row in range(1, 8):
            for strip in range(2, 10):
                p = b.base.get(("ccd", (fov, row, strip)))
                p = b.base.get(("strip", (strip,)), b.base[("global", ())]) if p is None else p
                parts["base", f"{fov}{row}{strip}"] = p + B @ m.c[V.ccd(dict(fov=fov, row=row, strip=strip))].reshape(-1, V.NX)[0]
                if "m" in kinds:
                    parts["mu", f"{fov}{row}{strip}"], parts["mu2", f"{fov}{row}{strip}"] = m.c[V.ccd(dict(fov=fov, row=row, strip=strip))][1:] @ B.T
                if "c" in kinds:
                    parts["ccol2", f"{fov}{row}{strip}"], parts["ccol3", f"{fov}{row}{strip}"] = m.c[V.ccd(dict(fov=fov, row=row, strip=strip))].reshape(-1, V.NX)[1:] @ B.T
    g, n = m.g @ B.T, len(m.groups)
    new = {k if "u" in kinds else k.removeprefix(lib): g[i] for i, k in enumerate(m.groups) if "u" in kinds or k.startswith(lib)}
    old = {i: p for (k, i), p in b.corr.items() if k == "gate"}
    for i in {*new, *old}:
        parts["gate", i] = new.get(i, 0) + old.get(i, 0)
    if "G" in kinds:
        for i, k in enumerate(("ungated", "gated")):
            parts["Q", k], parts["Q2", k] = g[n + 2 * i], g[n + 2 * i + 1]
        n += 4
    else:
        parts["Q2", "ungated"] = parts["Q2", "gated"] = g[n]
        n += 1
    for f in (1, 2):
        for k in range(len(V.STEPS)):
            parts["step", f"{f}:{k + 1}"] = g[n + (f - 1) * len(V.STEPS) + k]
    n += 2 * len(V.STEPS)
    if "u" in kinds:
        parts["colour", "L"] = g[n]
    for i in range(1, len(V.RED)):
        parts["red", str(i)] = g[-len(V.RED) + i]
    parts |= {("year" if k == "time" else k, i): p for (k, i), p in b.corr.items() if k in ("time", "colour")}
    V._cached(V.TDIR[lib])
    h0 = fits.PrimaryHDU()
    hd = h0.header
    for k, v in dict(LIBRARY=lib, VERSION="v2", STATUS="experimental", VARIANT=variant, NOISE_A=L.A_REL, NOISE_B=L.B_WIN, SIGMA0=5.0, COL_C0=b.c0, COL_MIN=b.cmin,
                     COL_MAX=b.cmax, COL_CLIP=b.clip, QMAX=V.QMAX, REV_MIN=L.REV_MIN, CODE=commit).items():
        hd[k] = v
    for line in R.__doc__.splitlines():
        hd.add_comment(line.replace("^", "**"))
    t = fits.BinTableHDU.from_columns([fits.Column("KIND", "7A", array=[k[0] for k in parts]), fits.Column("ID", "8A", array=[k[1] for k in parts]),
                                       fits.Column("PROFILE", f"{len(GRID)}E", array=np.array(list(parts.values())))], name="PARTS")
    fn = out / f"gaia_dr4_empirical_lsf_v2_{lib}.fits"
    fits.HDUList([h0, fits.ImageHDU(GRID, name="X"), t, *(fits.ImageHDU(np.array(v, float), name=k) for k, v in (("STEPS", V.STEPS), ("NODES", V.RED), ("YEDGES", b.year_edges)))]).writeto(fn, overwrite=True)
    lsf, worst, n = R.LSF2(fn), 0.0, 0
    red = pd.concat([s[s.lib == lib].head(4), V.singles(red=True).query("lib == @lib").tail(8)])
    for path in red.path:
        for w in V.read_windows(path)[::10]:
            ref = m(w)(GRID)
            got = lsf.profile(w["fov"], w["row"], w["strip"], 4 if w["gate"] < 0 else w["gate"], w["year"], w["Q"], w["bp_rp"], w["mu"])
            ref *= R.SAMPLE / (0.5 * ref.sum())
            worst, n = max(worst, float(np.abs(got - ref).max())), n + 1
    print(f"{fn}: {len(parts)} profiles, {fn.stat().st_size / 1e6:.1f} MB; reader against the fit code: {n} windows, largest difference {worst:.1e} (peak ~0.3)")
