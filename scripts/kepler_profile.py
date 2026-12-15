"""Profile chi2 over the orbital period: Keplerian fits with P fixed on a grid (images, optionally + astrometry).

    uv run scripts/kepler_profile.py TARGET TEMPLATE_DIR --seed SEED_joint.ecsv [--ea EA.parquet] [--plx MAS]

A 5.5-yr arc of a decades-long orbit rarely fixes P; the profile shows which periods (and, through
a and the parallax, which total masses M = (a/plx)^3/P^2) the data allow.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize

ap = argparse.ArgumentParser()
ap.add_argument("target"); ap.add_argument("tdir"); ap.add_argument("--seed", required=True)
ap.add_argument("--ea"); ap.add_argument("--plx", type=float)
ap.add_argument("--pgrid", type=float, nargs=3, default=[4, 300, 14], metavar=("PMIN", "PMAX", "N"))
pa_ = ap.parse_args()

# reuse the Keplerian machinery (data model, astrometry, seeds' helpers) of kepler_fit.py
argv = [pa_.target, pa_.tdir, "--seed", pa_.seed] + (["--ea", pa_.ea, "--joint"] if pa_.ea else [])
sys.argv = ["kepler_fit"] + argv
src = open(Path(__file__).parent / "kepler_fit.py").read().split("# --- seeds: Thiele-Innes")[0]
g = {"__file__": str(Path(__file__).parent / "kepler_fit.py")}
exec(compile(src, "kepler_fit", "exec"), g)
T, TREF, seed, kepler_xy, objective, chi2_img = g["T"], g["TREF"], g["seed"], g["kepler_xy"], g["objective"], g["chi2_img"]
EA, ast_fit = g["EA"], g["ast_fit"]
quad = "acc_ra*" in seed.colnames
tau = T - TREF
sd_ra = seed["dra*"] + seed["mu_ra*"] * tau + (0.5 * seed["acc_ra*"] * tau**2 if quad else 0)
sd_de = seed["ddec"] + seed["mu_dec"] * tau + (0.5 * seed["acc_dec"] * tau**2 if quad else 0)
tt = np.linspace(T.min(), T.max(), 40)
o = np.argsort(T)
tr_ra, tr_de = np.interp(tt, T[o], np.asarray(sd_ra)[o]), np.interp(tt, T[o], np.asarray(sd_de)[o])

def fit_at(P, starts):
    """best of Powell fits at fixed P from the given full parameter vectors (log P is replaced by P)"""
    best = (np.inf, None)
    for p0 in starts:
        def fu(u, P=P):  # P fixed; e, f via logistic transforms
            p = np.r_[np.log10(P), 0.97 / (1 + np.exp(-u[0])), u[1:6], 0.02 + 0.98 / (1 + np.exp(-u[6]))]
            v = objective(p)
            return v if np.isfinite(v) else 1e30
        e0, f0 = np.clip(p0[1], 1e-3, 0.969), np.clip(p0[7], 0.021, 0.999)
        u0 = np.r_[np.log(e0 / (0.97 - e0)), p0[2:7], np.log((f0 - 0.02) / (1 - f0))]
        r = minimize(fu, u0, method="Powell", options=dict(xtol=1e-4, ftol=1e-7, maxfev=6000))
        if r.fun < best[0]:
            best = (r.fun, np.r_[np.log10(P), 0.97 / (1 + np.exp(-r.x[0])), r.x[1:6], 0.02 + 0.98 / (1 + np.exp(-r.x[6]))])
    return best


PS = np.logspace(np.log10(pa_.pgrid[0]), np.log10(pa_.pgrid[1]), int(pa_.pgrid[2]))
sol = []
for P in PS:
    cands = []
    for e in (0.0, 0.2, 0.4, 0.6, 0.8):
        for ph in np.linspace(0, 1, 16, endpoint=False):
            X, Y = kepler_xy(P, e, TREF - ph * P, tt)
            M = np.column_stack([X, Y])
            (Bc, Gc), *_ = np.linalg.lstsq(M, tr_ra, rcond=None)
            (Ac, Fc), *_ = np.linalg.lstsq(M, tr_de, rcond=None)
            res = np.sum((M @ [Bc, Gc] - tr_ra) ** 2 + (M @ [Ac, Fc] - tr_de) ** 2)
            cands.append((res, [np.log10(P), e, ph, Ac, Bc, Fc, Gc, float(seed["f"])]))
    cands.sort(key=lambda z: z[0])
    ev = sorted(((objective(np.array(c[1])), c[1]) for c in cands[:15]), key=lambda z: z[0])[:2]
    sol.append(fit_at(P, [p0 for _, p0 in ev]))
    print(f"P={P:7.1f} yr  first pass chi2 {sol[-1][0]:9.0f}", flush=True)
# continuation: the optimiser at a fixed P often stops in a local minimum, so the profile jumped between neighbouring
# periods; start each P also from its neighbours' solutions (phase rescaled), up and down the grid, until nothing improves
for sweep in range(4):
    improved = False
    for order in (range(1, len(PS)), range(len(PS) - 2, -1, -1)):
        for k_ in order:
            nb = sol[k_ - 1] if order.step == 1 else sol[k_ + 1]
            p0 = nb[1].copy()
            p0[2] = p0[2] * 10 ** nb[1][0] / PS[k_]  # same periastron time T0 = TREF - phase * P at the new P
            r_ = fit_at(PS[k_], [p0])
            if r_[0] < sol[k_][0] - 0.5:
                sol[k_] = r_; improved = True
    print(f"continuation sweep {sweep + 1}: " + " ".join(f"{c:.0f}" for c, _ in sol), flush=True)
    if not improved:
        break

rows = []
for P, (chi_, p) in zip(PS, sol):
    A, B, F, G = p[3:7]
    u = (A**2 + B**2 + F**2 + G**2) / 2; v = A * G - B * F
    a = np.sqrt(u + np.sqrt(max((u + v) * (u - v), 0)))
    row = dict(P=P, chi2=chi_, chi2_img=chi2_img(p), e=p[1], a=a, f=p[7])
    if EA is not None:
        ca, q, eq = ast_fit(p)
        row.update(k=q[5], plx=q[2])
    plx = pa_.plx or row.get("plx")
    if plx:
        row["mass"] = (a / plx) ** 3 / P**2
    rows.append(row)
    print(f"P={P:7.1f} yr  chi2 {chi_:9.0f} (img {row['chi2_img']:8.0f})  e={p[1]:.2f}  a={a:6.1f} mas  f={p[7]:.2f}"
          + (f"  k={row['k']:+.3f}" if "k" in row else "") + (f"  M={row['mass']:.2f} Msun" if "mass" in row else ""), flush=True)
t = Table(rows=rows)
t.write(str(Path(pa_.target).with_suffix("")) + "_Pprofile.ecsv", overwrite=True)
c = np.asarray(t["chi2"]); print(f"best P {t['P'][np.argmin(c)]:.1f} yr; periods within dchi2 < 100 of the minimum: "
                                f"{t['P'][c - c.min() < 100].min():.1f}-{t['P'][c - c.min() < 100].max():.1f} yr")
