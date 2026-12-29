"""Test the epoch-image fit against DR4 NSS photocentre orbits (P = 2-6 yr): the relative orbit of a pair has the
photocentre orbit's P, e, T0, i and Omega; it is the photocentre orbit scaled by s = 1/k, k = beta - B.

    uv run scripts/nss_orbit_fit.py TARGET.parquet TEMPLATE_DIR FIT_quad.ecsv SOURCE_ID [--t0ref 2017.5] [--out OUT.ecsv]

1. shape fixed: companion on s * (NSS Thiele-Innes track), fit s and f (both signs of s, i.e. both orientations);
2. free Keplerian fit started from the NSS elements scaled by the best s;
compared with the linear/quadratic fit of the full run. NSS elements from data/xmatch/nss_orbit.parquet.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.optimize import minimize

ap = argparse.ArgumentParser()
ap.add_argument("target"); ap.add_argument("tdir"); ap.add_argument("seed"); ap.add_argument("sid", type=int)
ap.add_argument("--t0ref", type=float, default=2017.5); ap.add_argument("--out")
a_ = ap.parse_args()

seed = Table.read(a_.seed)[0]
sys.argv = ["joint_fit", a_.target, a_.tdir, "--start", "0", "0", "--quad"]
if "window_g" in seed.colnames:
    sys.argv.append(f"--g={seed['window_g']}")
src = open(Path(__file__).parent / "joint_fit.py").read().split("if a.start:")[0]
g = {"__file__": str(Path(__file__).parent / "joint_fit.py")}
exec(compile(src, "joint_fit", "exec"), g)
S, C, TAU, TREF, window_chi2 = g["S"], g["C"], g["TAU"], g["TREF"], g["window_chi2"]
T = TAU + TREF
t0 = time.time()

o = pd.read_parquet("data/xmatch/nss_orbit.parquet")
o = o[(o.source_id == a_.sid) & o.solution_type.isin(["Orbital", "AstroSpectroSB1", "OrbitalAlternative"])]
o = o.sort_values("significance", ascending=False).iloc[0]
P0, e0, T00 = o.period / 365.25, float(o.eccentricity), a_.t0ref + o.t_periastron / 365.25
TI = np.array([o.a_thiele_innes, o.b_thiele_innes, o.f_thiele_innes, o.g_thiele_innes], float)  # A, B, F, G [mas]
if not np.all(np.isfinite(TI)):
    # 'Orbital' solutions come with Campbell elements only
    w_, O_, i_ = np.radians([o.arg_periastron, o.pos_ascending_node, o.inclination]); a0 = float(o.semi_major_axis)
    TI = a0 * np.array([np.cos(w_) * np.cos(O_) - np.sin(w_) * np.sin(O_) * np.cos(i_),
                        np.cos(w_) * np.sin(O_) + np.sin(w_) * np.cos(O_) * np.cos(i_),
                        -np.sin(w_) * np.cos(O_) - np.cos(w_) * np.sin(O_) * np.cos(i_),
                        -np.sin(w_) * np.sin(O_) + np.cos(w_) * np.cos(O_) * np.cos(i_)])
assert np.all(np.isfinite(TI)), f"no usable NSS orbit for {a_.sid}"


def kepler_xy(P, e, T0, t):
    M = 2 * np.pi * (t - T0) / P
    E = M.copy()
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)


def track(P, e, T0, ti, t):
    A, B, F, G = ti
    X, Y = kepler_xy(P, e, T0, t)
    return B * X + G * Y, A * X + F * Y   # dra*, ddec


def chi2_track(P, e, T0, ti, f):
    dra, dde = track(P, e, T0, ti, T)
    return float(np.sum(window_chi2(dra * S + dde * C, f)))


# 1. shape fixed: scan s on a grid (both signs), then refine (s, f)
a_ph = float(o.semi_major_axis)
best = (np.inf, None)
for s in np.r_[-np.geomspace(1, 400 / max(a_ph, 0.3), 40), np.geomspace(1, 400 / max(a_ph, 0.3), 40)]:
    for f in (0.1, 0.3, 0.6, 0.9):
        c = chi2_track(P0, e0, T00, s * TI, f)
        if c < best[0]:
            best = (c, (s, f))


def obj1(u):
    s, f = u[0], 1 / (1 + np.exp(-u[1]))
    return chi2_track(P0, e0, T00, s * TI, f)


s0, f0 = best[1]
r1 = minimize(obj1, [s0, np.log(f0 / (1 - f0))], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=0.1, maxfev=400))
s1, f1 = r1.x[0], 1 / (1 + np.exp(-r1.x[1])); chi_fix = r1.fun

# 2. free Keplerian from the scaled NSS orbit
def to_p(u):
    return 10 ** u[0], 0.97 / (1 + np.exp(-u[1])), u[2], u[3:7], 1 / (1 + np.exp(-u[7]))


u0 = np.r_[np.log10(P0), np.log(max(e0, 1e-3) / (0.97 - min(e0, 0.96))), T00, s1 * TI, np.log(f1 / (1 - f1))]
r2 = minimize(lambda u: chi2_track(*to_p(u)), u0, method="Powell", options=dict(xtol=1e-4, ftol=1e-7, maxfev=6000))
P2, e2, T02, ti2, f2 = to_p(r2.x); chi_free = r2.fun
corr = float(ti2 @ TI / np.linalg.norm(ti2) / np.linalg.norm(TI))   # shape agreement of the two Thiele-Innes vectors
s2 = float(ti2 @ TI / (TI @ TI))

beta = f1 / (1 + f1); k = 1 / s1; B = beta - k
q = B / (1 - B) if 0 < B < 1 else np.nan
res = dict(source_id=a_.sid, G=float(g.get("G", np.nan)) if "G" in g else np.nan, P_nss=P0, e_nss=e0, T0_nss=T00,
           a_phot=a_ph, chi2_single=float(seed["chi2_single"]), chi2_quad=float(seed["chi2"]), n_win=int(seed["n_win"]),
           chi2_fixed=chi_fix, s=s1, f=f1, a_rel=abs(s1) * a_ph, k=k, B=B, q=q,
           chi2_free=chi_free, P_free=P2, e_free=e2, T0_free=T02, f_free=f2, ti_corr=corr, s_free=s2, t0ref=a_.t0ref,
           **{f"{k_}_free": v for k_, v in zip("ABFG", ti2)}, secs=time.time() - t0)
print(" ".join(f"{k_}={v:.4g}" if isinstance(v, float) else f"{k_}={v}" for k_, v in res.items()))
if a_.out:
    Table(rows=[res]).write(a_.out, overwrite=True)
