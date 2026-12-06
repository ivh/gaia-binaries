"""Fit an unresolved pair in DR4 epoch images with empirical per-CCD LSFs from template stars.

    uv run scripts/fit_pair.py TARGET.csv TEMPLATE_DIR --orb6 "A 1223AB" [--nnull 4]

Steps: per-(fov,row,strip) LSFs from templates -> noise-model calibration -> leave-one-out null
test on a few templates -> per-transit projected separation w for the target -> relative
position per year and with linear motion, compared with the ORB6 orbit.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("target"); ap.add_argument("tdir")
ap.add_argument("--orb6"); ap.add_argument("--nnull", type=int, default=4)
ap.add_argument("--f", type=float, nargs="+", default=[0.6, 0.8, 1.0])
a = ap.parse_args()
out = Path(a.target).with_suffix("")

tmpl = {fn.stem: L.read_windows(fn) for fn in sorted(Path(a.tdir).glob("*.csv"))}
tmpl = {k: v for k, v in tmpl.items() if len(v) > 50}
allw = [w for v in tmpl.values() for w in v]
print(f"{len(tmpl)} templates, {len(allw)} windows, {len({L.key(w) for w in allw})} (fov,row,strip) combos")

# --- LSFs and noise calibration
lsfs = L.build_lsf_set(allw)
R, P, Fs = [], [], []
for w in allw:
    l = L.get_lsf(lsfs, w)
    r = least_squares(lambda q: q[1] * l(w["x"] - q[0]) - w["p"], [L.peak(w["x"], w["p"]), np.nansum(w["p"])])
    R.append(r.fun); P.append(w["p"]); Fs.append(np.full(len(w["p"]), r.x[1]))
R, P, Fs = map(np.concatenate, (R, P, Fs))
# fit var(resid) = p + (A p)^2 + (B F)^2 in bins of p/F
bins = [0, 0.005, 0.02, 0.05, 0.15, 0.3, 0.7]
rows = []
for lo, hi in zip(bins[:-1], bins[1:]):
    s = (P / Fs >= lo) & (P / Fs < hi)
    rows.append((np.median(P[s] / Fs[s]), np.mean((R[s] / Fs[s]) ** 2) - np.median(P[s] / Fs[s] ** 2)))
rows = np.array(rows)
c = np.linalg.lstsq(np.c_[rows[:, 0] ** 2, np.ones(len(rows))], np.clip(rows[:, 1], 0, None), rcond=None)[0]
L.A_REL, L.B_WIN = float(np.sqrt(max(c[0], 1e-6))), float(np.sqrt(max(c[1], 1e-10)))
print("residual rms/F by p/F bin:", [f"{p:.3f}:{np.sqrt(max(v, 0)):.4f}" for p, v in rows])
print(f"noise model: A_REL={L.A_REL:.4f}  B_WIN={L.B_WIN:.5f}")

# --- target
tw = L.read_windows(a.target)
tg = L.group_transits(tw)
print(f"target: {len(tw)} windows in {len(tg)} transits")
res = {}
for f in a.f:
    rr = []
    for tid, ws in tg.items():
        if len(ws) < 4:
            continue
        wv, sw, chi2, chi1, dof = L.fit_transit(ws, lsfs, f)
        rr.append((tid, ws[0]["year"], np.mean([w["theta"] for w in ws]), wv, sw, chi2, chi1, dof))
    res[f] = np.array(rr)
    print(f"f={f}: total chi2 {res[f][:, 5].sum():.0f}  (single-star model {res[f][:, 6].sum():.0f}, dof {res[f][:, 7].sum():.0f})")
fbest = min(res, key=lambda f: res[f][:, 5].sum())
T = res[fbest]
tid, yr, th, wv, sw, chi2, chi1, dof = T.T
print(f"best f={fbest}; median sigma_w {np.nanmedian(sw):.1f} mas; median dchi2(single-pair) {np.median(chi1 - chi2):.0f}")

# --- null test: leave-one-out LSFs, fit templates as if binaries
null = []
for name in list(tmpl)[: a.nnull]:
    lo = L.build_lsf_set([w for k, v in tmpl.items() if k != name for w in v])
    for t2, ws in L.group_transits(tmpl[name]).items():
        if len(ws) >= 4:
            null.append(L.fit_transit(ws, lo, fbest)[:2])
null = np.array(null)
if len(null):
    print(f"null test ({a.nnull} templates, {len(null)} transits): |w| median {np.median(np.abs(null[:, 0])):.1f} mas, "
          f"90th pct {np.percentile(np.abs(null[:, 0]), 90):.1f}, median sigma_w {np.nanmedian(null[:, 1]):.1f}")

# --- orbit: |w| = |dra sin(th) + ddec cos(th)| (sign degenerate for f~1)
s, c_ = np.sin(np.deg2rad(th)), np.cos(np.deg2rad(th))
tau = yr - 2017.5
# formal sigma_w diverges near w=0 (w degenerate with an x0 shift there), which would drop exactly
# the informative near-zero transits; use uniform weights and take errors from the fit scatter
err = np.ones_like(wv)


def model(q, lin=True):
    dra = q[0] + (q[2] * tau if lin else 0); dde = q[1] + (q[3] * tau if lin else 0)
    return dra * s + dde * c_


def fit_orbit(mask, lin=True):
    best = None
    for pa in np.arange(0, 180, 10):
        q0 = [90 * np.sin(np.deg2rad(pa)), 90 * np.cos(np.deg2rad(pa))] + ([0, 0] if lin else [])
        r = least_squares(lambda q: (np.abs(model(q, lin)) - np.abs(wv))[mask] / err[mask], q0, loss="soft_l1", f_scale=10)
        if best is None or r.cost < best.cost:
            best = r
    J = best.jac; cov = np.linalg.inv(J.T @ J) * 2 * best.cost / max(mask.sum() - len(best.x), 1)
    return best.x, np.sqrt(np.diag(cov))


good = np.isfinite(wv)
q, e = fit_orbit(good)
scat = np.abs(np.abs(model(q)) - np.abs(wv))[good]
print(f"per-transit |w| scatter about the linear-motion fit: robust rms {1.4826 * np.median(scat):.1f} mas")
rho, pa = np.hypot(q[0], q[1]), np.degrees(np.arctan2(q[0], q[1])) % 180
print(f"linear-motion fit (J2017.5): dra*={q[0]:.1f}±{e[0]:.1f} ddec={q[1]:.1f}±{e[1]:.1f} mas  -> rho={rho:.1f} mas, PA={pa:.1f}° (mod 180)")
print(f"   motion: {q[2]:.1f}±{e[2]:.1f}, {q[3]:.1f}±{e[3]:.1f} mas/yr")

orb = None
if a.orb6:
    spec = importlib.util.spec_from_file_location("orb6", Path(__file__).parent / "orb6.py")
    orb6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(orb6)
    ot = Table.read("data/orb6_close_2017.ecsv")
    ot = ot[[n.replace(" ", "") == a.orb6.replace(" ", "") for n in ot["name"]]][0]
    orb = lambda y: orb6.rho_theta({k: np.full(np.size(y), ot[k]) for k in ("P", "T0", "e", "omega", "Node", "i", "a")}, np.atleast_1d(y))
    r0, p0 = orb(2017.5)
    print(f"ORB6 {a.orb6} at 2017.5: rho={1000 * r0[0]:.1f} mas, PA={p0[0]:.1f}° (mod 180: {p0[0] % 180:.1f}°)")

print("\nper-year fits (constant position within each year):")
print(" year   N   rho [mas]        PA mod180 [deg]   ORB6 rho   ORB6 PA mod180")
yb = []
for y0 in range(2014, 2021):
    m = good & (yr >= y0 + 0.5) & (yr < y0 + 1.5)
    if m.sum() < 8:
        continue
    tau_b = tau.copy()
    qq, ee = fit_orbit(m, lin=False)
    rr_, pp_ = np.hypot(*qq), np.degrees(np.arctan2(qq[0], qq[1])) % 180
    er = np.hypot(qq[0] * ee[0], qq[1] * ee[1]) / rr_; ep = np.degrees(np.hypot(qq[1] * ee[0], qq[0] * ee[1]) / rr_**2)
    ym = np.mean(yr[m])
    o_r, o_p = (orb(ym) if orb else (np.array([np.nan]), np.array([np.nan])))
    yb.append((ym, rr_, er, pp_, ep, 1000 * o_r[0], o_p[0] % 180))
    print(f"{ym:7.2f} {m.sum():3d}  {rr_:6.1f} ± {er:4.1f}    {pp_:6.1f} ± {ep:4.1f}      {1000 * o_r[0]:6.1f}    {o_p[0] % 180:6.1f}")
yb = np.array(yb)

# --- plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
o = np.argsort(th)
ax[0].plot(th[good], np.abs(wv[good]), "o", ms=3, label="|w| per transit")
ax[0].set_ylim(0, 160)
tt = np.linspace(0, 360, 361)
ax[0].plot(tt, np.abs(q[0] * np.sin(np.deg2rad(tt)) + q[1] * np.cos(np.deg2rad(tt))), "C1-", label="fit (J2017.5)")
if orb:
    r0, p0 = orb(2017.5)
    ax[0].plot(tt, np.abs(1000 * r0[0] * np.cos(np.deg2rad(tt - p0[0]))), "k:", label="ORB6 (J2017.5)")
if len(null):
    ax[0].axhspan(0, np.percentile(np.abs(null[:, 0]), 90), color="0.85", label="null test 90%")
ax[0].set_xlabel("scan angle θ [deg]"); ax[0].set_ylabel("|projected separation w| [mas]"); ax[0].legend(fontsize=8)
if len(yb):
    ax[1].errorbar(yb[:, 0], yb[:, 1], yb[:, 2], fmt="o", label="Gaia epoch images")
    ax[2].errorbar(yb[:, 0], yb[:, 3], yb[:, 4], fmt="o", label="Gaia epoch images")
if orb:
    yy = np.linspace(2014.5, 2020.1, 100); r_, p_ = orb(yy)
    ax[1].plot(yy, 1000 * r_, "k:", label="ORB6"); ax[2].plot(yy, p_ % 180, "k:", label="ORB6")
ax[1].set_ylabel("ρ [mas]"); ax[2].set_ylabel("PA mod 180 [deg]")
for x_ in ax[1:]:
    x_.set_xlabel("year"); x_.legend(fontsize=8)
fig.suptitle(f"{out.name}  {a.orb6 or ''}  (f={fbest})")
fig.tight_layout(); fig.savefig(f"{out}_fit.png", dpi=110)
Table(T, names=["tid", "year", "theta", "w", "sigma_w", "chi2", "chi2_single", "dof"]).write(f"{out}_wfit.ecsv", overwrite=True)
print(f"\nwrote {out}_fit.png, {out}_wfit.ecsv")
