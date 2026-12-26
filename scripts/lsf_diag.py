"""Which factors does the empirical-LSF residual depend on? Mean residual profiles per factor bin.

    uv run scripts/lsf_diag.py TEMPLATE_DIR template_table.ecsv [more.ecsv ...]
"""
import os
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402

os.environ.setdefault("GAIA_RELEASE_LSF", "")  # works on the v1 libraries as built from the templates

tdir = sys.argv[1]
meta = vstack([Table.read(f) for f in sys.argv[2:]])
col = {int(s): (float(b), float(g)) for s, b, g in zip(meta["source_id"], meta["bp_rp"], meta["g"])}
field = {}
for f in sys.argv[2:]:
    for s in Table.read(f)["source_id"]:
        field[int(s)] = Path(f).stem
lsfs = L.cached_lsfs(tdir)
wins = [w for f in sorted(Path(tdir).glob("*.csv")) for w in L.read_windows(f)]
grid = np.arange(-400, 401, 20.0)
rows = []
for w in wins:
    l = L.get_lsf(lsfs, w)
    r = least_squares(lambda q: q[1] * l(w["x"] - q[0]) - w["p"], [L.peak(w["x"], w["p"]), np.nansum(w["p"])])
    x0, F = r.x
    res = (w["p"] - F * l(w["x"] - x0)) / F
    b = np.digitize(w["x"] - x0, grid) - 1
    prof = np.full(len(grid) - 1, np.nan)
    for k in np.unique(b):
        if 0 <= k < len(prof):
            prof[k] = np.mean(res[b == k])
    br, g = col.get(w["src"], (np.nan, np.nan))
    rows.append((w["year"], br, g, w["gate"], w["fov"], w["row"], w["strip"], field.get(w["src"], "?"), prof))
yr, br, g, gate, fov, row, strip, fld = (np.array([r[i] for r in rows]) for i in range(8))
ybin = np.digitize(yr, [2016.0, 2017.3, 2018.6])
P = np.array([r[8] for r in rows])
mid = 0.5 * (grid[1:] + grid[:-1])
print(f"{len(P)} windows; overall residual rms (per 20-mas bin, frac of F): {np.nanstd(P):.4f}")


def report(name, labels):
    u = [v for v in np.unique(labels) if np.sum(labels == v) > 200]
    means = np.array([np.nanmean(P[labels == v], axis=0) for v in u])
    ns = [np.sum(labels == v) for v in u]
    noise = np.nanstd(P) / np.sqrt(min(ns))
    spread = np.nanstd(means, axis=0)
    k = np.nanargmax(spread)
    print(f"{name:10s} bins={len(u)}  rms spread of bin-mean profiles {np.nanmean(spread):.4f} (max {spread[k]:.4f} at {mid[k]:+.0f} mas)  noise~{noise:.4f}")
    return u, means


report("year", np.digitize(yr, [2016.0, 2017.3, 2018.6]))
report("colour", np.digitize(br, [0.65, 0.85, 1.1]))
report("G", np.digitize(g, [8.5, 9.5, 10.2]))
report("gate", gate)
report("field", fld)
report("fov", fov)
report("row", row)
report("strip", strip)
# time dependence *within* each CCD (FoV x strip): spread of the year-bin means around that CCD's mean
sp = []
for fv in (1, 2):
    for st in range(2, 10):
        m = (fov == fv) & (strip == st)
        if m.sum() < 400:
            continue
        mm = np.array([np.nanmean(P[m & (ybin == b)], axis=0) for b in range(4) if np.sum(m & (ybin == b)) > 50])
        sp.append(np.nanstd(mm, axis=0))
sp = np.array(sp)
print(f"yr|ccd      groups={len(sp)}  mean rms spread of year-bin profiles within a CCD {np.nanmean(sp):.4f}  (max {np.nanmax(sp):.4f})")
u, m = report("year4", np.digitize(yr, [2016.0, 2017.3, 2018.6]))
print("mean residual profile by year bin (x100, every 2nd bin from -300 mas):")
sel = slice(5, 36, 2)
print("   x:", " ".join(f"{v:+5.0f}" for v in mid[sel]))
for v, mm in zip(u, m):
    print(f"  {v}:", " ".join(f"{100*q:+5.2f}" for q in mm[sel]))
u, m = report("G4", np.digitize(g, [8.5, 9.5, 10.2]))
for v, mm in zip(u, m):
    print(f"  {v}:", " ".join(f"{100*q:+5.2f}" for q in mm[sel]))

print("\ngate values: count, median G, mean residual profile (x100)")
print("   x:", " ".join(f"{v:+5.0f}" for v in mid[sel]))
for v in np.unique(gate):
    m = gate == v
    if m.sum() < 30:
        continue
    print(f"  gate {v:4d}: n={m.sum():5d} G~{np.nanmedian(g[m]):5.2f} |", " ".join(f"{100*q:+5.2f}" for q in np.nanmean(P[m], axis=0)[sel]))
