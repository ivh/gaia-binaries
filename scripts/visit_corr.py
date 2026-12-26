"""Per-visit LSF corrections from co-temporal single stars (templates) of a field.

    uv run scripts/visit_corr.py FIT_TDIR OUT.npz TEMPLATE_DIR [TEMPLATE_DIR ...]

For every template window the residual against the FIT_TDIR LSF, normalised by the fitted flux, is binned on
a grid in x - x0. Profiles are summed per (field, visit, FoV) and per source, so that joint_fit.py
--visitcorr can form leave-one-out means (excluding the target itself). A field is identified by the nearest
of the template field centres, a visit by gaps of more than 20 days between transits of that field.
"""
import os
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402

os.environ.setdefault("GAIA_RELEASE_LSF", "")  # works on the v1 libraries as built from the templates

GRID = np.arange(-400, 401, 10.0)
FIELDS = {"A1223": (326.26, 12.17), "A2700": (357.94, -6.60)}


def field_of(src, pos):
    ra, de = pos[src]
    return min(FIELDS, key=lambda k: (ra - FIELDS[k][0]) ** 2 * np.cos(np.radians(de)) ** 2 + (de - FIELDS[k][1]) ** 2)


def visit_edges(years, gap=20 / 365.25):
    y = np.sort(years)
    return y[np.r_[0, np.flatnonzero(np.diff(y) > gap) + 1]]  # first epoch of each visit


if __name__ == "__main__":
    fit_tdir, out = sys.argv[1], sys.argv[2]
    pos = {}
    for f in ("data/a1223_templates.ecsv", "data/a2700_templates.ecsv", "data/faint_templates.ecsv"):
        t = Table.read(f)
        pos.update({int(s): (float(r), float(d)) for s, r, d in zip(t["source_id"], t["ra"], t["dec"])})
    lsfs = L.cached_lsfs(fit_tdir)
    recs = []
    for d in sys.argv[3:]:
        for fn in L.template_files(d):
            for w in L.read_windows(fn):
                l = L.get_lsf(lsfs, w)
                r = least_squares(lambda q: q[1] * l(w["x"] - q[0]) - w["p"], [L.peak(w["x"], w["p"]), np.nansum(w["p"])])
                x0, F = r.x
                if F <= 0:
                    continue
                res = (w["p"] - F * l(w["x"] - x0)) / F
                prof = np.interp(GRID, w["x"] - x0, res, left=np.nan, right=np.nan)
                recs.append((field_of(w["src"], pos), w["year"], w["fov"], w["src"], prof))
    keys, sums, cnts, srcs = [], [], [], []
    edges = {f: visit_edges(np.array([r[1] for r in recs if r[0] == f])) for f in FIELDS}
    acc = {}
    for f, y, fov, src, prof in recs:
        v = int(np.searchsorted(edges[f], y, side="right") - 1)
        k = (f, v, fov, src)
        s_, c_ = acc.get(k, (np.zeros(len(GRID)), np.zeros(len(GRID))))
        ok = np.isfinite(prof)
        s_[ok] += prof[ok]; c_[ok] += 1
        acc[k] = (s_, c_)
    np.savez(out, grid=GRID, keys=np.array([f"{k[0]}|{k[1]}|{k[2]}|{k[3]}" for k in acc]),
             sums=np.array([v[0] for v in acc.values()]), cnts=np.array([v[1] for v in acc.values()]),
             **{f"edges_{f}": e for f, e in edges.items()})
    print(f"{len(recs)} windows -> {len(acc)} (field, visit, FoV, source) cells; visits: "
          + ", ".join(f"{f} {len(e)}" for f, e in edges.items()))
