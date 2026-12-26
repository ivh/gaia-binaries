"""Does charge-transfer inefficiency (CTI) leave a pair-like signature in the template LSF residuals?

    uv run scripts/cti_test.py TEMPLATE_DIR EA_DIR [--out cti_windows.ecsv]

For every 2-D window of every template (single star) we fit the LSF (position, flux) and measure two
statistics of the normalised residual r(x) = (p - F l(x - x0)) / F:
  W = mean r in the core (|x - x0| < 60 mas) minus mean r in the wings (100-300 mas): a broadening,
      which is how an unresolved pair mainly changes the profile (~ f w^2 l'');
  A = mean r on the +x side minus the -x side (60-300 mas): an asymmetry, the classic CTI tail.
Both are related to the distance (in time) to the last charge injection on that CCD (from the epoch
astrometry, joined on transit_id), to mission time, to magnitude and to gate. A pair signal varies with scan
angle as cos 2(theta - PA): for each template we compare the second-harmonic amplitude of W(theta) with a
permutation null (theta shuffled), before and after removing the CI dependence.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402

os.environ.setdefault("GAIA_RELEASE_LSF", "")  # works on the v1 libraries as built from the templates

ap = argparse.ArgumentParser()
ap.add_argument("tdir"); ap.add_argument("eadir"); ap.add_argument("--out")
ap.add_argument("--reuse", action="store_true", help="read the window table from --out instead of refitting")
a = ap.parse_args()
rng = np.random.default_rng(3)

ci = {}
for f in sorted(Path(a.eadir).glob("*.parquet")):
    for r in pq.read_table(f).to_pylist():
        ci[(int(r["source_id"]), int(r["transit_id"]))] = np.array([np.nan if v is None else v for v in r["source_dist_to_last_ci"]], float)
print(f"epoch astrometry: {len(ci)} transits")

lsfs = None if a.reuse else L.cached_lsfs(a.tdir)
rows = []
for fn in ([] if a.reuse else L.template_files(a.tdir)):
    for w in L.read_windows(fn):
        d = ci.get((w["src"], w["tid"]))
        if d is None:
            continue
        l = L.get_lsf(lsfs, w)
        r = least_squares(lambda q: q[1] * l(w["x"] - q[0]) - w["p"], [L.peak(w["x"], w["p"]), np.nansum(w["p"])])
        x0, F = r.x
        if F <= 0:
            continue
        u = w["x"] - x0
        res = (w["p"] - F * l(u)) / F
        core, wing = np.abs(u) < 60, (np.abs(u) > 100) & (np.abs(u) < 300)
        pos, neg = (u > 60) & (u < 300), (u < -60) & (u > -300)
        if not (core.any() and wing.any() and pos.any() and neg.any()):
            continue
        rows.append(dict(src=w["src"], tid=w["tid"], strip=w["strip"], row=w["row"], fov=w["fov"], gate=w["gate"],
                         year=w["year"], theta=w["theta"], F=F, dci=d[w["strip"]],
                         W=np.mean(res[core]) - np.mean(res[wing]), A=np.mean(res[pos]) - np.mean(res[neg])))
t = Table.read(a.out) if a.reuse else Table(rows=rows)
meta = {}
for f in ("data/a1223_templates.ecsv", "data/a2700_templates.ecsv", "data/faint_templates.ecsv"):
    m = Table.read(f)
    meta.update({int(s): float(g) for s, g in zip(m["source_id"], m["g"])})
t["g"] = [meta.get(int(s), np.nan) for s in t["src"]]
if a.out and not a.reuse:
    t.write(a.out, overwrite=True)
print(f"{len(t)} windows of {len(set(t['src']))} templates; {np.isfinite(t['dci']).mean():.2f} with CI distance")
dci = np.asarray(t["dci"], float)
print(f"source_dist_to_last_ci: min {np.nanmin(dci):.3g} median {np.nanmedian(dci):.3g} max {np.nanmax(dci):.3g}")


def binned(name, x, edges, fmt="{:.3g}"):
    print(f"\n{name}:   bin           N      mean W (x1e3)      mean A (x1e3)")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi) & np.isfinite(t["W"])
        if m.sum() < 50:
            continue
        W, A = np.asarray(t["W"][m]), np.asarray(t["A"][m])
        print(f"   [{fmt.format(lo)}, {fmt.format(hi)})  {m.sum():6d}   {1e3 * W.mean():+7.3f} +- {1e3 * W.std() / np.sqrt(m.sum()):.3f}"
              f"   {1e3 * A.mean():+7.3f} +- {1e3 * A.std() / np.sqrt(m.sum()):.3f}")


ok = np.isfinite(dci)
binned("distance to last charge injection (quantiles)", dci, np.r_[np.nanquantile(dci, [0, .1, .25, .5, .75, .9]), np.inf])
binned("year", np.asarray(t["year"]), [2014.5, 2016.0, 2017.3, 2018.6, 2020.1], "{:.1f}")
binned("G", np.asarray(t["g"]), [7, 9, 10, 11, 12, 13.1], "{:.0f}")

# CI dependence, removed per (gate, strip) with a linear fit in log(dci); its size relative to the scatter
lg = np.log10(np.clip(dci, 1, None))
for stat in ("W", "A"):
    y = np.asarray(t[stat]).copy()
    m = ok & np.isfinite(y)
    X = np.c_[np.ones(m.sum()), lg[m] - np.nanmedian(lg)]
    c, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    e = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * np.var(y[m] - X @ c))
    print(f"\n{stat} = {c[0]:+.2e} + ({c[1]:+.2e} +- {e[1]:.1e}) * dlog10(dci)   [{c[1] / e[1]:+.1f} sigma]")
    resid = y.copy()
    for key in set(zip(t["gate"], t["strip"])):
        mk = m & (np.asarray(t["gate"]) == key[0]) & (np.asarray(t["strip"]) == key[1])
        if mk.sum() > 20:
            Xk = np.c_[np.ones(mk.sum()), lg[mk]]
            ck, *_ = np.linalg.lstsq(Xk, y[mk], rcond=None)
            resid[mk] = y[mk] - Xk @ ck + ck[0] + ck[1] * np.nanmedian(lg)
    t[stat + "_ci"] = resid

# per template: second-harmonic amplitude of W(theta) against a theta-permutation null
print("\nsecond harmonic of W(theta) per template, as a ratio to its permutation null (median of 200 shuffles):")
for stat in ("W", "W_ci"):
    ratios, pvals = [], []
    for s in sorted(set(t["src"])):
        m = (np.asarray(t["src"]) == s) & np.isfinite(t[stat])
        if m.sum() < 80:
            continue
        th = np.radians(np.asarray(t["theta"][m])); y = np.asarray(t[stat][m]) - np.mean(t[stat][m])

        def amp(thv):
            X = np.c_[np.cos(2 * thv), np.sin(2 * thv)]
            cc, *_ = np.linalg.lstsq(X, y, rcond=None)
            return np.hypot(*cc)
        a0 = amp(th)
        null = np.array([amp(rng.permutation(th)) for _ in range(200)])
        ratios.append(a0 / np.median(null)); pvals.append(np.mean(null >= a0))
    ratios, pvals = np.array(ratios), np.array(pvals)
    print(f"  {stat:5s}: {len(ratios)} templates, ratio median {np.median(ratios):.2f}, "
          f"p < 0.01 for {np.sum(pvals < 0.01)} (expected {0.01 * len(pvals):.1f}), p < 0.05 for {np.sum(pvals < 0.05)} "
          f"(expected {0.05 * len(pvals):.1f})")

# phase of the second harmonic: common to the stars of a field? (time-dependent LSF width mapped onto scan
# angle by the scanning law would give a common phase; neighbours or star-specific effects a random one)
pos = {}
for f in ("data/a1223_templates.ecsv", "data/a2700_templates.ecsv", "data/faint_templates.ecsv"):
    mt = Table.read(f)
    pos.update({int(s): ("A1223" if d > 0 else "A2700") for s, d in zip(mt["source_id"], mt["dec"])})
fld = np.array([pos[int(s)] for s in t["src"]])
amp, ph, sf, sg = [], [], [], []
for s in sorted(set(t["src"])):
    m = np.asarray(t["src"]) == s
    th = np.radians(np.asarray(t["theta"][m])); y = np.asarray(t["W"][m]) - np.mean(t["W"][m])
    c, *_ = np.linalg.lstsq(np.c_[np.cos(2 * th), np.sin(2 * th)], y, rcond=None)
    amp.append(np.hypot(*c)); ph.append(np.arctan2(c[1], c[0])); sf.append(pos[int(s)]); sg.append(meta.get(int(s), np.nan))
amp, ph, sf, sg = map(np.array, (amp, ph, sf, sg))
print("\nphase coherence of the second harmonic of W(theta) per field (mean resultant length R, Rayleigh p):")
for F in ("A1223", "A2700"):
    for lo, hi in ((7, 11), (11, 13.1)):
        m = (sf == F) & (sg >= lo) & (sg < hi); n = m.sum()
        R = np.hypot(np.mean(np.cos(ph[m])), np.mean(np.sin(ph[m])))
        print(f"  {F} G {lo}-{hi}: N={n:2d}  amplitude median {1e3 * np.median(amp[m]):.2f}e-3  R={R:.2f} "
              f"(random ~{1 / np.sqrt(n):.2f})  p~{np.exp(-n * R**2):.1e}")

# field-averaged W per visit (visits = groups of transits separated by more than 20 days)
yr, th_all, W = np.asarray(t["year"]), np.asarray(t["theta"]), np.asarray(t["W"])
for F in ("A1223", "A2700"):
    m = fld == F
    o = np.argsort(yr[m]); y, w, a_ = yr[m][o], W[m][o], th_all[m][o]
    cuts = np.r_[0, np.flatnonzero(np.diff(y) > 20 / 365.25) + 1, len(y)]
    vals = [(np.median(y[i:j]), 1e3 * np.mean(w[i:j]), 1e3 * np.std(w[i:j]) / np.sqrt(j - i), np.median(a_[i:j]))
            for i, j in zip(cuts[:-1], cuts[1:]) if j - i >= 100]
    v = np.array([x[1] for x in vals])
    print(f"\n{F}: {len(vals)} visits, field-mean W per visit (1e-3): range {v.min():+.2f} to {v.max():+.2f}, rms {v.std():.2f}")
    for yy, mw, ew, aa in vals:
        print(f"   {yy:.2f}  {mw:+6.2f} +- {ew:.2f}   theta {aa:5.0f}")
