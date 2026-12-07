"""Full-run size and yield estimates from a random_index sample (scripts/sample_counts.py output).

usage: full_run_counts.py data/sample_g13_1e-3.ecsv [--mc 200000]
"""
import argparse
from pathlib import Path

import numpy as np
import pyvo
from astropy.table import Table, join, vstack

ap = argparse.ArgumentParser()
ap.add_argument("sample")
ap.add_argument("--mc", type=int, default=200_000)
a = ap.parse_args()

t = Table.read(a.sample)
# NSS-solution rows have ruwe/ipd_* nulled in gaia_source; all_source_astrometry keeps the single-star values
cache = Path(a.sample).with_suffix(".astro.ecsv")
if not cache.exists():
    svc = pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap")
    ids = np.asarray(t["source_id"])
    parts = []
    for i in range(0, len(ids), 1000):
        q = ("SELECT source_id, ruwe AS ruwe_as, ipd_gof_harmonic_amplitude AS hamp_as, "
             "ipd_gof_harmonic_phase AS hph_as, ipd_frac_multi_peak AS mp_as "
             f"FROM gaiadr4.all_source_astrometry WHERE source_id IN ({','.join(map(str, ids[i:i + 1000]))})")
        parts.append(svc.run_sync(q, maxrec=100_000).to_table())
    vstack(parts).write(cache)
t = join(t, Table.read(cache), keys="source_id", join_type="left")
N_GS = 2_000_033_276  # max(random_index)+1 in gaiadr4.gaia_source
scale = N_GS / t.meta["random_index_max"]
MB_PER_SRC, S_FETCH, S_FIT = 3.5, 2.5, 45.0  # page-level DZA read; joint fit, one core

g = np.asarray(t["g"], float)
plx = np.ma.filled(t["parallax"], np.nan).astype(float)
ruwe_gs = np.ma.filled(t["ruwe"], np.nan).astype(float)
ruwe = np.ma.filled(t["ruwe_as"], np.nan).astype(float)
mp = np.ma.filled(t["mp_as"], 0).astype(float)
hamp = np.ma.filled(t["hamp_as"], np.nan).astype(float)
nss = np.ma.filled(t["nss"], 0).astype(int) != 0
has_img = np.ma.filled(t["has_epoch_image"], False).astype(bool)
bprp = np.ma.filled(t["bp_rp"], np.nan).astype(float)


def line(name, m):
    n = m.sum() * scale
    print(f"{name:58s} {m.sum():7d} {n:12.3g} {n * MB_PER_SRC / 1e6:8.2f} TB {n * S_FETCH / 86400:7.1f} d"
          f" {n * S_FIT / 86400:8.0f} core-d")


print(f"sample {len(t)} rows, scale {scale:.1f}\n")
print(f"{'selection':58s} {'sample':>7s} {'all-sky':>12s} {'DZA':>11s} {'fetch':>9s} {'fit':>15s}")
base = has_img & (g < 13)
line("G<13, has_epoch_image", base)
line("  ... no epoch image", ~has_img & (g < 13))
for lo, hi in ((0, 8), (8, 10.5), (10.5, 11.5), (11.5, 12.5), (12.5, 13)):
    line(f"  G {lo}-{hi}", base & (g >= lo) & (g < hi))
line("  parallax missing (NSS-derived etc.)", base & ~np.isfinite(plx))
line("  NSS flag set", base & nss)
print()
for r in (1.25, 1.4, 2, 3):
    m = base & (ruwe > r) & (mp <= 2)
    line(f"RUWE>{r}, mp<=2", m)
    line(f"RUWE>{r}, mp<=2, NSS=0", m & ~nss)
line("RUWE missing in gaia_source (NSS rows)", base & ~np.isfinite(ruwe_gs))
line("RUWE missing in all_source_astrometry", base & ~np.isfinite(ruwe))
for r in (1.4, 2):
    for h in (0.3, 0.4, 0.6):
        line(f"RUWE>{r}, mp<=2, hamp>{h} (catalogue pre-screen)", base & (ruwe > r) & (mp <= 2) & (hamp > h))
line("RUWE>1.4, mp>2 (excluded by mp cut)", base & (ruwe > 1.4) & (mp > 2))
print()
for p in (2, 5, 10):
    line(f"RUWE>1.4, mp<=2, plx>{p}", base & (ruwe > 1.4) & (mp <= 2) & (plx > p))
line("pilot cut: G 8-10.5, plx>10, RUWE>3, mp<=2, NSS=0",
     (g > 8) & (g < 10.5) & (plx > 10) & (ruwe > 3) & (mp <= 2) & ~nss & has_img)

# --- population model: companions per primary, Raghavan+2010 log-normal periods, flat q, circular orbits
print("\nPopulation-model yield (all G<13 with plx/err>5; no RUWE selection)")
rng = np.random.default_rng(1)
logP = rng.normal(5.03, 2.28, a.mc)  # days
q = rng.uniform(0.1, 1.0, a.mc)
cosi = rng.uniform(-1, 1, a.mc)
phi = rng.uniform(0, 2 * np.pi, a.mc)
proj = np.sqrt(1 - (1 - cosi**2) * np.sin(phi) ** 2)
MG_tab = np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
M_tab = np.array([4.0, 3.0, 2.3, 1.75, 1.4, 1.15, 0.95, 0.83, 0.72, 0.62, 0.52, 0.42, 0.33])
COMP_FREQ = 0.46

good = base & np.isfinite(plx) & (plx > 0)
pe = np.ma.filled(t["parallax_error"], np.nan).astype(float)
good &= plx / pe > 5
MG = g + 5 * np.log10(plx / 100)
giant = (MG < 3.0) & (bprp > 0.95)
M1 = np.interp(-MG, -MG_tab, M_tab)
M1[giant] = 1.5
# flux ratio for MS companions: f = q^4.5 (G band, rough); giants: MS companion invisible unless q~1
f = q**4.5

windows = {"40-60 mas, f>=0.6": (40, 60, 0.6), "60-120 mas, f>=0.1": (60, 120, 0.1),
           "120-200 mas, f>=0.1": (120, 200, 0.1)}
idx = np.flatnonzero(good)
sub = rng.choice(idx, size=min(len(idx), 4000), replace=False)
yields = {k: np.zeros(len(sub)) for k in windows}
for j, i in enumerate(sub):
    P_yr = 10 ** logP / 365.25
    a_au = (M1[i] * (1 + q) * P_yr**2) ** (1 / 3)
    rho = a_au * proj * plx[i]  # mas
    for k, (lo, hi, fmin) in windows.items():
        # G 11-13 injection grid: f >= 0.1 only from 90 mas, f >= 0.3 from 60 mas
        fmin_ = fmin if g[i] < 11 else np.where(rho < 90, max(fmin, 0.3), fmin)
        ok = (rho >= lo) & (rho < hi) & (f >= fmin_)
        if giant[i]:
            ok &= q > 0.97
        yields[k][j] = COMP_FREQ * ok.mean()
w = good.sum() / len(sub) * scale
for k, y in yields.items():
    print(f"  {k:24s} {y.sum() * w:10.3g} pairs   dwarfs {y[~giant[sub]].sum() * w:10.3g}"
          f"   giants {y[giant[sub]].sum() * w:9.3g}")
tot = sum(y for y in yields.values())
print(f"  {'total 40-200 mas':24s} {tot.sum() * w:10.3g}   (= {tot.mean() * 100:.2f} % of {good.sum() * scale:.3g} stars)")
print(f"  giants are {giant[good].mean() * 100:.0f} % of the stars")
gs = giant[sub]
for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 1e9)):
    m = (plx[sub] >= lo) & (plx[sub] < hi)
    print(f"  plx {lo}-{hi:g}: {m.sum() * w:10.3g} stars, {tot[m].sum() * w:9.3g} pairs ({tot[m].mean() * 100:.2f} %)")
