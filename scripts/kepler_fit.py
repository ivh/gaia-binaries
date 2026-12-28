"""Keplerian relative orbit from DR4 epoch images, optionally constrained jointly with the epoch astrometry.

    uv run scripts/kepler_fit.py TARGET TEMPLATE_DIR --seed SEED_joint.ecsv [--plx MAS] [--ea EA.parquet]
                                 [--joint] [--orb6 NAME]

The relative position of the fainter component is written with Thiele-Innes constants,
  ddec = A X + F Y,  dra* = B X + G Y,  X = cos E - e,  Y = sqrt(1-e^2) sin E,
so for fixed (P, e, T0) it is linear in (A, B, F, G). Seeds: a grid in (P, e, phase), with A..G fitted by
least squares to the track of a previous linear/quadratic fit (--seed); the best seeds start a Powell fit of
(log P, e, phase, A, B, F, G, f) to the image chi2. With --ea, the epoch astrometry (AF, used_by_agis_al) is
fitted for (offsets, parallax, proper motion, k) with the photocentre following k * Delta(t), k = beta - B;
with --joint its chi2 (errors rescaled to chi2/dof = 1) is added to the image chi2 in the orbit fit.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import minimize

ap = argparse.ArgumentParser()
ap.add_argument("target"); ap.add_argument("tdir"); ap.add_argument("--seed", required=True)
ap.add_argument("--plx", type=float); ap.add_argument("--ea"); ap.add_argument("--joint", action="store_true")
ap.add_argument("--orb6")
k_args = ap.parse_args()

seed = Table.read(k_args.seed)[0]
quad = "acc_ra*" in seed.colnames
sys.argv = ["joint_fit", k_args.target, k_args.tdir, "--start", "0", "0"] + (["--quad"] if quad else [])
if "window_g" in seed.colnames:
    sys.argv.append(f"--g={seed['window_g']}")
src = open(Path(__file__).parent / "joint_fit.py").read().split("if a.start:")[0]
g = {"__file__": str(Path(__file__).parent / "joint_fit.py")}
exec(compile(src, "joint_fit", "exec"), g)
S, C, TAU, TREF, window_chi2, NW = g["S"], g["C"], g["TAU"], g["TREF"], g["window_chi2"], g["NW"]
T = TAU + TREF
t0 = time.time()


def kepler_xy(P, e, T0, t):
    M = 2 * np.pi * (t - T0) / P
    E = M.copy()
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)


def rel_pos(p, t):
    P, e, ph, A, B, F, G = 10 ** p[0], p[1], p[2], *p[3:7]
    X, Y = kepler_xy(P, e, TREF - ph * P, t)
    return B * X + G * Y, A * X + F * Y  # dra*, ddec


def chi2_img(p):
    dra, dde = rel_pos(p, T)
    return float(np.sum(window_chi2(dra * S + dde * C, p[7])))


# --- epoch astrometry (photocentre), optional
EA = None
if k_args.ea:
    import pyarrow.parquet as pq
    w_, sw_, th_, pf_, t_ = [], [], [], [], []
    for r in pq.read_table(k_args.ea).to_pylist():
        tt = np.array(r["obs_time_tcb"][1:], float)
        x = np.array([np.nan if v is None else v for v in r["centroid_pos_al"][1:]], float)
        e = np.array([np.nan if v is None else v for v in r["centroid_pos_error_al"][1:]], float)
        a = np.array([np.nan if v is None else v for v in r["scan_pos_angle"][1:]], float)
        u = np.array([bool(v) for v in r["used_by_agis_al"][1:]])
        ok = u & np.isfinite(x) & np.isfinite(e) & (e > 0) & (np.abs(x) < 1e5)
        w_ += list(x[ok]); sw_ += list(e[ok]); th_ += list(np.deg2rad(a[ok])); pf_ += [r["parallax_factor_al"]] * ok.sum()
        t_ += list(2010.0 + tt[ok] * 1e-9 / (365.25 * 86400))
    w_, sw_, th_, pf_, t_ = map(np.array, (w_, sw_, th_, pf_, t_))
    s_, c_ = np.sin(th_), np.cos(th_); tau_ = t_ - TREF
    base = np.column_stack([s_, c_, pf_, s_ * tau_, c_ * tau_])
    # error rescaling from a free 9-parameter (acceleration + jerk) fit, so the astrometry has chi2/dof ~ 1
    A9 = np.column_stack([base, 0.5 * s_ * tau_**2, 0.5 * c_ * tau_**2, s_ * tau_**3 / 6, c_ * tau_**3 / 6])
    p9, *_ = np.linalg.lstsq(A9 / sw_[:, None], w_ / sw_, rcond=None)
    r9 = (w_ - A9 @ p9) / sw_
    scale = np.sqrt(r9 @ r9 / (len(w_) - 9))
    EA = dict(w=w_, sw=sw_ * scale, s=s_, c=c_, t=t_, base=base, scale=scale)
    print(f"epoch astrometry: {len(w_)} AF obs; errors rescaled by {scale:.1f} (9-parameter fit)")


def ast_fit(p):
    dra, dde = rel_pos(p, EA["t"])
    A = np.column_stack([EA["base"], dra * EA["s"] + dde * EA["c"]])
    q, *_ = np.linalg.lstsq(A / EA["sw"][:, None], EA["w"] / EA["sw"], rcond=None)
    r = (EA["w"] - A @ q) / EA["sw"]
    cov = np.linalg.inv((A / EA["sw"][:, None]).T @ (A / EA["sw"][:, None]))
    return float(r @ r), q, np.sqrt(np.diag(cov))


def objective(p):
    c = chi2_img(p)
    if k_args.joint and EA is not None:
        c += ast_fit(p)[0]
    return c


# --- seeds: Thiele-Innes least squares to the track of the seed fit
tau = T - TREF
sd = [seed["dra*"] + seed["mu_ra*"] * tau + (0.5 * seed["acc_ra*"] * tau**2 if quad else 0),
      seed["ddec"] + seed["mu_dec"] * tau + (0.5 * seed["acc_dec"] * tau**2 if quad else 0)]
tt = np.linspace(T.min(), T.max(), 40)
tr_ra = np.interp(tt, np.sort(T), np.asarray(sd[0])[np.argsort(T)])
tr_de = np.interp(tt, np.sort(T), np.asarray(sd[1])[np.argsort(T)])
cands = []
for P in np.logspace(np.log10(2), np.log10(500), 50):
    for e in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9):
        for ph in np.linspace(0, 1, 16, endpoint=False):
            X, Y = kepler_xy(P, e, TREF - ph * P, tt)
            M = np.column_stack([X, Y])
            (Bc, Gc), *_ = np.linalg.lstsq(M, tr_ra, rcond=None)
            (Ac, Fc), *_ = np.linalg.lstsq(M, tr_de, rcond=None)
            res = np.sum((M @ [Bc, Gc] - tr_ra) ** 2 + (M @ [Ac, Fc] - tr_de) ** 2)
            cands.append((res, [np.log10(P), e, ph, Ac, Bc, Fc, Gc, float(seed["f"])]))
cands.sort(key=lambda z: z[0])
# evaluate the 40 best track matches on the images, start Powell from the 4 best
ev = sorted(((chi2_img(np.array(c[1])), c[1]) for c in cands[:40]), key=lambda z: z[0])[:4]
print(f"seed fit chi2 {seed['chi2']:.0f}; best Keplerian seeds on images: {[round(e_[0]) for e_ in ev]}  ({time.time() - t0:.0f}s)")
# Powell with bounds returned points worse than its start here, so optimise in unbounded variables
# (e and f through logistic transforms) and keep the best point ever evaluated as a safety net.
def to_u(p):
    e_, f_ = np.clip(p[1], 1e-3, 0.969), np.clip(p[7], 0.021, 0.999)
    return np.r_[p[0], np.log(e_ / (0.97 - e_)), p[2:7], np.log((f_ - 0.02) / (1.0 - f_))]


def from_u(u):
    return np.r_[u[0], 0.97 / (1 + np.exp(-u[1])), u[2:7], 0.02 + 0.98 / (1 + np.exp(-u[7]))]


track = {"f": np.inf, "p": None}


def obj_u(u):
    p_ = from_u(u)
    if not (0.0 <= p_[0] <= np.log10(3000)):
        return 1e30
    v = objective(p_)
    if not np.isfinite(v):
        return 1e30
    if v < track["f"]:
        track["f"], track["p"] = v, p_
    return v


best = None
for c0, p0 in ev:
    track["f"], track["p"] = np.inf, None
    r = minimize(obj_u, to_u(np.array(p0, float)), method="Powell", options=dict(xtol=1e-4, ftol=1e-7, maxfev=10000))
    bf, bp = track["f"], track["p"]
    print(f"  start P={10 ** p0[0]:.1f} e={p0[1]:.1f} (chi2 {c0:.0f}) -> P={10 ** bp[0]:.2f} e={bp[1]:.2f} obj {bf:.0f}", flush=True)
    if best is None or bf < best[0]:
        best = (bf, bp)


class _R:
    pass


best_r = _R(); best_r.fun, best_r.x = best
best = best_r
p = best.x
P, e = 10 ** p[0], p[1]
p[2] = p[2] - np.round(p[2])  # report the periastron passage nearest the data (phase in [-0.5, 0.5])
A, B, F, G = p[3:7]
u = (A**2 + B**2 + F**2 + G**2) / 2; v = A * G - B * F
a = np.sqrt(u + np.sqrt((u + v) * (u - v)))
wpO = np.arctan2(B - F, A + G); wmO = np.arctan2(-B - F, A - G)
om, Om = (wpO + wmO) / 2, (wpO - wmO) / 2
# ((A-G)^2 + (B+F)^2) / ((A+G)^2 + (B-F)^2) = tan^4(i/2)
inc = 2 * np.arctan((((A - G) ** 2 + (B + F) ** 2) / ((A + G) ** 2 + (B - F) ** 2)) ** 0.25)
if Om < 0:  # Omega to [0, pi): shifting Omega by pi needs omega shifted by pi too (same projected orbit)
    Om += np.pi; om += np.pi
ci = chi2_img(p)
print(f"\nKeplerian: P = {P:.2f} yr, e = {e:.3f}, T0 = {TREF - p[2] * P:.2f}, a = {a:.1f} mas, i = {np.degrees(inc):.1f}, "
      f"Omega = {np.degrees(Om):.1f} (Omega and omega + 180 deg describe the same track), omega = {np.degrees(om) % 360:.1f}, f = {p[7]:.3f}")
print(f"image chi2: Keplerian {ci:.0f}  vs seed ({'quadratic' if quad else 'linear'}) {seed['chi2']:.0f}  (single star {seed['chi2_single']:.0f})")
out = dict(target=Path(k_args.target).stem, P=P, e=e, T0=TREF - p[2] * P, a=a, inc=np.degrees(inc), Omega=np.degrees(Om),
           omega=np.degrees(om) % 360, f=p[7], chi2_img=ci, chi2_seed=float(seed["chi2"]), chi2_single=float(seed["chi2_single"]),
           n_win=int(seed["n_win"]), joint=bool(k_args.joint))
if k_args.plx:
    M = (a / k_args.plx) ** 3 / P**2
    print(f"total mass (a/plx)^3/P^2 = {M:.2f} Msun  (plx {k_args.plx:.3f} mas)")
    out["mass"] = M
if EA is not None:
    ca, q, eq = ast_fit(p)
    beta = p[7] / (1 + p[7]); kk = q[5]; Bm = beta - kk
    print(f"photocentre: k = beta - B = {kk:+.4f} ± {eq[5]:.4f} -> B = {Bm:.3f}" + (f", q = {Bm / (1 - Bm):.2f}" if 0 < Bm < 1 else "")
          + f";  astrometric parallax {q[2]:.3f} ± {eq[2]:.3f} mas; ast chi2/dof {ca / (len(EA['w']) - 6):.2f}")
    out.update(k=kk, e_k=eq[5], B=Bm, plx_ast=q[2], e_plx_ast=eq[2], chi2_ast=ca)
    if k_args.plx is None:
        out["mass"] = (a / q[2]) ** 3 / P**2
        print(f"total mass with astrometric parallax: {out['mass']:.2f} Msun")
if k_args.orb6:
    import importlib.util
    spec = importlib.util.spec_from_file_location("orb6", Path(__file__).parent / "orb6.py")
    orb6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(orb6)
    ot = orb6.parse("data/orb6orbits.txt")
    ot = ot[[n.replace(" ", "") == k_args.orb6.replace(" ", "") for n in ot["name"]]]
    ot = ot[np.argmax(np.nan_to_num(ot["last"]))]
    print(f"ORB6 {k_args.orb6}: P = {ot['P']:.2f} yr, e = {ot['e']:.3f}, a = {1000 * ot['a']:.1f} mas, i = {ot['i']:.1f}, "
          f"Omega = {ot['Node'] % 180:.1f}, omega = {ot['omega']:.1f}, T0 = {ot['T0']:.2f}")
    yy = np.linspace(T.min(), T.max(), 7)
    rr, pp = orb6.rho_theta({kk_: np.full(len(yy), ot[kk_]) for kk_ in ("P", "T0", "e", "omega", "Node", "i", "a")}, yy)
    ox, oy = 1000 * rr * np.sin(np.radians(pp)), 1000 * rr * np.cos(np.radians(pp))
    gx, gy = rel_pos(p, yy)
    # one orientation for the whole orbit (the one closer on average), not the closer one per epoch
    d_same, d_flip = np.hypot(gx - ox, gy - oy), np.hypot(gx + ox, gy + oy)
    dd = d_same if np.median(d_same) <= np.median(d_flip) else d_flip
    print("position difference to ORB6 across the Gaia window (mas):", np.round(dd, 1).tolist())
    out["dpos_orb6_max"] = float(dd.max()); out["dpos_orb6_med"] = float(np.median(dd))
Table(rows=[out]).write(str(Path(k_args.target).with_suffix("")) + ("_kepjoint.ecsv" if k_args.joint else "_kep.ecsv"), overwrite=True)
print(f"({time.time() - t0:.0f}s)")
