"""Joint pixel-level fit of a close pair to all DR4 epoch-image windows of one source.

    uv run scripts/joint_fit.py TARGET.csv TEMPLATE_DIR --g G [--orb6 NAME] [--quad] [--nboot 30]

Global parameters: relative position of the fainter component at the mean data epoch (dra*, ddec) [mas],
linear relative motion [mas/yr] (+ acceleration with --quad), flux ratio f <= 1.
Each window's primary position x0 and flux F are profiled out (F analytic, x0 Gauss-Newton).
Build the optional C implementation with uv run scripts/fit_native.py. Set GAIA_FIT_BACKEND=numpy
to compare with the reference implementation or GAIA_FIT_BACKEND=native to require the compiled one.
"""

import argparse
import importlib.util
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from fit_errors import formal_errors  # noqa: E402
from fit_solutions import alternative  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("target"); ap.add_argument("tdir")
ap.add_argument("--orb6"); ap.add_argument("--quad", action="store_true")
ap.add_argument("--also-quad", type=Path, metavar="DIR", help="reuse setup and seeds for a second, quadratic fit in DIR")
ap.add_argument("--output-dir", type=Path, help="write the fit here instead of beside the input")
ap.add_argument("--cached-colour", help=argparse.SUPPRESS)
ap.add_argument("--g", type=float, help="catalogue G for clean 2-D window selection (omit for older fits)")
ap.add_argument("--nboot", type=int, default=0)
ap.add_argument("--powell", action="store_true", help="old optimiser (Powell, cold x0 profiling) for comparison")
ap.add_argument("--noplot", action="store_true")
ap.add_argument("--visitcorr", help="npz from visit_corr.py: add the leave-one-out per-visit residual profile of "
                "co-temporal field stars to each window's LSF (experimental)")
ap.add_argument("--start", nargs=2, type=float, help="initial dra* ddec [mas]")
ap.add_argument("--wide", action="store_true", help="seeds out to 550 mas (default 250): companions near the window edge "
                "otherwise alias to false close pairs")
ap.add_argument("--inject", nargs=6, metavar=("DRA", "DDEC", "MURA", "MUDEC", "F", "TRUTH_TDIR"),
                help="add a synthetic companion drawn with the LSFs of TRUTH_TDIR (injection test)")
a = ap.parse_args()
out = Path(a.target).with_suffix("")
if a.output_dir:
    a.output_dir.mkdir(parents=True, exist_ok=True)
    out = a.output_dir / out.name

if a.also_quad and (a.quad or a.also_quad.resolve() == out.parent.resolve()):
    ap.error("--also-quad requires a linear fit and a separate output directory")
t0 = time.time()
rejected = dict(shape=0, gate=0, sat=0)
cuts = dict(g=a.g, rejected=rejected) if a.g is not None else {}
if a.cached_colour:
    sid, colour = a.cached_colour.split(",")
    previous = L._COLOURS
    try:
        L._COLOURS = {int(sid): float(colour)}
        wins = L.read_windows(a.target, **cuts)
    finally:
        L._COLOURS = previous  # a library rebuild also needs the template colours
else:
    wins = L.read_windows(a.target, **cuts)
if cuts:
    print("Rejected windows:", rejected)
    if not wins:
        sys.exit("no usable 2-D windows after gate and saturation cuts")
if a.inject:
    dra_i, dde_i, mra_i, mde_i, f_i = map(float, a.inject[:5])
    tl = L.cached_lsfs(a.inject[5])
    rng = np.random.default_rng(42)
    for w in wins:
        l = L.get_lsf(tl, w)
        r = least_squares(lambda qq: qq[1] * l(w["x"] - qq[0]) - w["p"], [L.peak(w["x"], w["p"]), np.nansum(w["p"])])
        tau = w["year"] - 2017.5; th = np.deg2rad(w["theta"])
        ws_ = (dra_i + mra_i * tau) * np.sin(th) + (dde_i + mde_i * tau) * np.cos(th)
        profile = l(w["x"] - r.x[0] - ws_)
        if not np.all((profile >= 0) & (profile <= 1)):
            raise ValueError(f"invalid companion LSF for {L.key(w)} at transit {w['tid']}")
        comp = f_i * r.x[1] * profile
        w["p"] = w["p"] + rng.poisson(comp).astype(float)
    print(f"injected dra*={dra_i} ddec={dde_i} mu={mra_i},{mde_i} f={f_i} using LSFs of {a.inject[5]}")
lsfs = L.cached_lsfs(a.tdir)
for w in wins:
    w["pk"] = L.peak(w["x"], w["p"])
assert len({len(w["x"]) for w in wins}) == 1, "expects 2-D windows (18 AL samples) only"
tids = np.array([w["tid"] for w in wins])
utid, TID = np.unique(tids, return_inverse=True)
summary = f"{len(wins)} windows, {len(utid)} transits; noise A={L.A_REL:.4f} B={L.B_WIN:.5f}  ({time.time() - t0:.0f}s)"
print(summary)
# reference epoch = mean epoch of the data: decorrelates position and motion, and is where the
# position is actually measured (a linear/quadratic model extrapolated to J2017.5 can be far off)
TREF = 2017.5 if a.inject else float(np.mean([w["year"] for w in wins]))

# --- vectorised data model. Each window's composite LSF (base x gate x time) is tabulated once on a
# fine grid; every model evaluation is then linear interpolation over all windows at once.
GS = 0.5
import fit_native  # noqa: E402 -- ac8_refit also executes this section on its own

native = fit_native.load()
GRID = np.arange(-L.GRID_MAX, L.GRID_MAX + GS, GS)
TAB = np.array([L.get_lsf(lsfs, w)(GRID) for w in wins])
if a.visitcorr:
    import visit_corr as VC
    vc = np.load(a.visitcorr)
    pos = {}
    for f_ in ("data/a1223_templates.ecsv", "data/a2700_templates.ecsv", "data/faint_templates.ecsv"):
        tt = Table.read(f_)
        pos.update({int(s_): (float(r_), float(d_)) for s_, r_, d_ in zip(tt["source_id"], tt["ra"], tt["dec"])})
    cell_sum, cell_cnt, own = {}, {}, {}
    for k, sm, ct in zip(vc["keys"], vc["sums"], vc["cnts"]):
        fld, v, fv, src = k.split("|")
        key = (fld, int(v), int(fv))
        cell_sum[key] = cell_sum.get(key, 0) + sm; cell_cnt[key] = cell_cnt.get(key, 0) + ct
        own[key + (int(src),)] = (sm, ct)
    nfix = 0
    for i, w in enumerate(wins):
        fld = VC.field_of(w["src"], pos)
        v = int(np.searchsorted(vc[f"edges_{fld}"], w["year"], side="right") - 1)
        key = (fld, v, w["fov"])
        if key not in cell_sum:
            continue
        sm_o, ct_o = own.get(key + (w["src"],), (0, 0))
        ct = cell_cnt[key] - ct_o
        if np.min(ct) < 20:
            continue
        TAB[i] += np.interp(GRID, vc["grid"], (cell_sum[key] - sm_o) / np.maximum(ct, 1), left=0, right=0)
        nfix += 1
    print(f"visit correction applied to {nfix} of {len(wins)} windows")
DTAB = np.gradient(TAB, GS, axis=1)
X = np.array([w["x"] for w in wins])
P = np.array([w["p"] for w in wins])
W2 = 1 / np.array([L.sig(w["p"], np.nansum(w["p"])) for w in wins]) ** 2
PK = np.array([w["pk"] for w in wins])
S = np.sin(np.deg2rad([w["theta"] for w in wins])); C = np.cos(np.deg2rad([w["theta"] for w in wins]))
TAU = np.array([w["year"] for w in wins]) - TREF
NW, NG = TAB.shape
P = np.nan_to_num(P)
if P.shape != (NW, 18):
    native = None


TABF, DTABF = TAB.ravel(), DTAB.ravel()


def lut(T, u, rows=None):
    """T[row, (u - GRID0)/GS] with linear interpolation; u has the window index as first axis."""
    Tf = TABF if T is TAB else DTABF if T is DTAB else T.ravel()
    if rows is None:
        rows = np.arange(len(u))
    off = (rows * NG).reshape((len(rows),) + (1,) * (u.ndim - 1))
    # NaN from a wild trial step: map to the grid edge so the step gets a poor chi2 and is rejected
    idx = np.clip(np.nan_to_num((u - GRID[0]) * (1 / GS), nan=0.0), 0, NG - 1.000001)
    i0 = idx.astype(np.intp)
    fr = idx - i0
    k = off + i0
    a0 = Tf[k]
    return a0 + (Tf[k + 1] - a0) * fr


def grid_x0(wsep, f, rows, K=31):
    """Grid search for x0 spanning both possible peak positions (primary at x0 or companion at x0+wsep)."""
    pk, ws = PK[rows], wsep[rows]
    lo = np.minimum(pk, pk - ws) - 40; hi = np.maximum(pk, pk - ws) + 40
    x0c = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, K)[None, :]
    u = X[rows][:, None, :] - x0c[:, :, None]
    M = (lut(TAB, u, rows) + f * lut(TAB, u - ws[:, None, None], rows)) / (1 + f)
    w2 = W2[rows][:, None, :]; p = P[rows][:, None, :]
    F = np.sum(M * p * w2, axis=2) / np.sum(M * M * w2, axis=2)
    c = np.sum((F[:, :, None] * M - p) ** 2 * w2, axis=2)
    return x0c[np.arange(len(rows)), np.argmin(c, axis=1)]


# WARM: x0 of the best point so far (start for the next evaluation); LAST: state of the latest evaluation.
# Warm-starting from rejected trial steps can trap x0 on a wrong branch, so only improvements update WARM.
WARM = dict(x0=None, wsep=None, f=None, cost=np.inf)
LAST = dict(x0=None, wsep=None, f=None, F=None, u=None)


def window_model(wsep, f, K=31, ngn=8, warm=False, x0_init=None):
    """Per-window model with F (linear) and x0 profiled out. Cold: grid search + ngn Gauss-Newton steps.
    Warm: start from the last x0 (re-grid only windows whose projected separation moved > 10 mas) and
    iterate Gauss-Newton to convergence; much cheaper inside a least-squares iteration."""
    search = np.zeros(NW, dtype=bool)
    if x0_init is not None:  # Gauss-Newton to convergence from a given start (e.g. the best-fit x0)
        x0, ngn = np.array(x0_init, float), 25
    elif warm and WARM["x0"] is not None and abs(f - WARM["f"]) < 0.2:
        x0 = WARM["x0"].copy()
        search = np.abs(wsep - WARM["wsep"]) > 10
        if search.any():
            ngn = max(ngn, 4)
        else:
            ngn = 6
    else:
        search[:] = True
        x0 = np.empty(NW)
    conv = warm or x0_init is not None
    if native is not None:
        F, r = fit_native.profile(native, TAB, DTAB, GRID[0], 1 / GS, X, P, W2, PK,
                                  wsep, f, x0, search, K, ngn, conv)
        LAST.update(x0=x0, wsep=wsep.copy(), f=f, F=F, u=X - x0[:, None])
        return r
    if search.any():
        x0[search] = grid_x0(wsep, f, np.flatnonzero(search), K)
    for it in range(ngn):
        u = X - x0[:, None]
        m = (lut(TAB, u) + f * lut(TAB, u - wsep[:, None])) / (1 + f)
        dm = (lut(DTAB, u) + f * lut(DTAB, u - wsep[:, None])) / (1 + f)
        F = np.sum(m * P * W2, axis=1) / np.sum(m * m * W2, axis=1)
        r = F[:, None] * m - P
        J = F[:, None] * dm
        step = np.clip(np.sum(J * r * W2, axis=1) / np.sum(J * J * W2, axis=1), -20, 20)
        x0 = x0 + step
        if conv and np.max(np.abs(step)) < 1e-3:
            break
    u = X - x0[:, None]
    m = (lut(TAB, u) + f * lut(TAB, u - wsep[:, None])) / (1 + f)
    F = np.sum(m * P * W2, axis=1) / np.sum(m * m * W2, axis=1)
    LAST.update(x0=x0, wsep=wsep.copy(), f=f, F=F, u=u)
    return F[:, None] * m - P


def window_chi2(wsep, f, K=31, ngn=8, warm=False):
    return np.sum(window_model(wsep, f, K, ngn, warm) ** 2 * W2, axis=1)


def profiled_chi2(wsep, f, x0_start):
    """Per-window chi2 with the same profiling as the reported best fit: the better of the cold profile
    (grid + Gauss-Newton) and Gauss-Newton started from x0_start (the best-fit x0)."""
    cc = window_chi2(wsep, f)
    if x0_start is None:
        return cc
    cw = np.sum(window_model(wsep, f, x0_init=x0_start) ** 2 * W2, axis=1)
    return np.minimum(cc, cw)


def sepv(q):
    dra = q[0] + q[2] * TAU + (0.5 * q[5] * TAU**2 if a.quad else 0)
    dde = q[1] + q[3] * TAU + (0.5 * q[6] * TAU**2 if a.quad else 0)
    return dra * S + dde * C


def chi2(q, wts=None):
    c = window_chi2(sepv(q), q[4])
    return float(np.sum(c if wts is None else wts * c))


SQW = np.sqrt(W2)


def fit_lm(q0, wts=None, fle1=False):
    """Levenberg-Marquardt on the residual vector with x0, F profiled out (variable projection). The
    Jacobian is analytic: model derivatives at fixed x0, F, projected orthogonal to each window's x0 and F
    directions. f = exp(s) is unbounded; f > 1 is the same model with the components swapped, which
    canonicalise() undoes. fle1: f = sigmoid(s) < 1 keeps the orientation (for the mirror solution)."""
    sw = SQW if wts is None else SQW * np.sqrt(wts)[:, None]
    WARM.update(x0=None, cost=np.inf)
    npq = len(q0)
    g = [S, C, S * TAU, C * TAU] + ([0.5 * S * TAU**2, 0.5 * C * TAU**2] if npq > 5 else [])
    geom = np.column_stack([*g[:4], np.zeros(NW), *g[4:]])

    def unpack(z):
        return np.r_[z[:4], 1 / (1 + np.exp(-z[4])) if fle1 else np.exp(z[4]), z[5:]]

    def res(z):
        q = unpack(z)
        r = (window_model(sepv(q), q[4], warm=True) * sw).ravel()
        c = float(r @ r)
        if c < WARM["cost"]:
            WARM.update(x0=LAST["x0"], wsep=LAST["wsep"], f=LAST["f"], cost=c)
        return r

    def jac(z):
        q = unpack(z); f = q[4]; wsep = sepv(q)
        if LAST["x0"] is None or np.any(LAST["wsep"] != wsep) or LAST["f"] != f:
            res(z)
        u, F = LAST["u"], LAST["F"][:, None]
        if native is not None:
            return fit_native.jacobian(native, TAB, DTAB, GRID[0], 1 / GS, u, wsep, f,
                                       f * (1 - f) if fle1 else f, LAST["F"], sw, geom)
        l0, l1 = lut(TAB, u), lut(TAB, u - wsep[:, None])
        d0, d1 = lut(DTAB, u), lut(DTAB, u - wsep[:, None])
        m = (l0 + f * l1) / (1 + f)
        dm_dw = -f * d1 / (1 + f)                    # d model / d wsep
        dm_ds = (f * (1 - f) if fle1 else f) * (l1 - l0) / (1 + f) ** 2   # d model / d s
        a_ = sw * m; b_ = sw * F * (d0 + f * d1) / (1 + f)   # window directions of F and x0
        cols = [sw * F * dm_dw * gi[:, None] for gi in g]
        cols.insert(4, sw * F * dm_ds)
        Jm = np.stack(cols, axis=-1)                 # (NW, 18, npar)
        G = np.stack([a_, b_], axis=-1)              # (NW, 18, 2)
        GtG = np.einsum("wik,wil->wkl", G, G) + 1e-12 * np.eye(2)
        GtJ = np.einsum("wik,wip->wkp", G, Jm)
        Jm = Jm - np.einsum("wik,wkp->wip", G, np.linalg.solve(GtG, GtJ))
        return Jm.reshape(-1, Jm.shape[-1])

    f0 = min(max(q0[4], 0.02), 0.98)
    z0 = np.r_[q0[:4], np.log(f0 / (1 - f0)) if fle1 else np.log(f0), q0[5:]]
    r = least_squares(res, z0, jac=jac, method="lm", x_scale="jac", xtol=1e-6, ftol=1e-8, max_nfev=200)
    # the cold profiler (grid + Gauss-Newton) occasionally leaves a window in a worse x0 minimum than the
    # warm-started one, so the reported chi2 takes the better of the two per window (before any A/B swap)
    qu = unpack(r.x)
    cw = np.sum(window_model(sepv(qu), qu[4], warm=True) ** 2 * W2, axis=1); x0w = LAST["x0"].copy()
    cc = window_chi2(sepv(qu), qu[4]); x0c = LAST["x0"].copy()
    c = np.minimum(cw, cc)
    x0b = np.where(cw <= cc, x0w, x0c)
    q = qu if fle1 else canonicalise(qu)
    if q[4] != qu[4]:  # components swapped: the new primary sits where the old companion was
        x0b = x0b + sepv(qu)
    WARM.update(x0=None, cost=np.inf)
    r.x, r.fun, r.nfev_total, r.x0 = q, float(np.sum(c if wts is None else wts * c)), r.nfev, x0b
    return r


def canonicalise(q):
    if q[4] > 1:  # companion brighter than "primary": swap roles -> relative vector flips, f -> 1/f
        q = np.r_[-q[:4], 1 / q[4], -q[5:]]
    return q


def fit_powell(q0, wts=None):
    from scipy.optimize import minimize
    lo = [-400, -400, -100, -100, 0.02] + ([-50, -50] if a.quad else [])
    hi = [400, 400, 100, 100, 1.0] + ([50, 50] if a.quad else [])
    return minimize(lambda qq: chi2(qq, wts), q0, method="Powell", bounds=list(zip(lo, hi)),
                    options=dict(xtol=1e-2, ftol=1e-5, maxfev=6000))


single_cold = window_chi2(np.zeros(NW), 0.0)
chi_single = float(np.sum(single_cold))  # pair_residuals reads this before the seed stage


def transit_scans(f, wide):
    """Per transit: chi2 over a grid of projected separations -> best |w| (cheap seed stage)."""
    radius = 550 if wide else 250
    wgrid = np.arange(-radius, radius + 1, 5.0)
    nper = np.bincount(TID)
    cc = np.array([np.bincount(TID, window_chi2(np.full(NW, wv), f), minlength=len(utid)) for wv in wgrid])
    th = np.degrees(np.arctan2(np.bincount(TID, S), np.bincount(TID, C))) % 360
    yr = np.bincount(TID, TAU) / nper + TREF
    ok = nper >= 4
    for limit in ((250, 550) if wide else (250,)):
        use = np.abs(wgrid) <= limit
        best = np.abs(wgrid[use][np.argmin(cc[use], axis=0)])
        yield np.c_[th, yr, best][ok]


def seeds_from_scan(sc, nbest=3, radii=(60, 120, 180)):
    th_, yr_, aw = sc.T
    s_, c_ = np.sin(np.deg2rad(th_)), np.cos(np.deg2rad(th_)); tau_ = yr_ - TREF
    found = []
    for pa0 in range(0, 180, 10):
        for r0 in radii:
            q0 = [r0 * np.sin(np.deg2rad(pa0)), r0 * np.cos(np.deg2rad(pa0)), 0, 0]
            r = least_squares(lambda qq: np.abs((qq[0] + qq[2] * tau_) * s_ + (qq[1] + qq[3] * tau_) * c_) - aw,
                              q0, loss="soft_l1", f_scale=10)
            found.append((r.cost, r.x))
    found.sort(key=lambda z: z[0])
    uniq = []
    for cost, x in found:  # distinct solutions only (|w| is invariant under the mirror)
        if all(min(np.hypot(*(x[:2] - u[:2])), np.hypot(*(x[:2] + u[:2]))) > 15 for u in uniq):
            uniq.append(x)
        if len(uniq) == nbest:
            break
    return uniq


if a.start:
    base = [(np.r_[a.start, 0, 0], 0.8)]
else:
    t1 = time.time()
    # a faint companion is often only seeded by a scan with small f; Powell mode keeps the old single scan
    base = []
    for fs in ((0.8,) if a.powell else (0.8, 0.15)):
        scans = transit_scans(fs, a.wide)
        base += [(b, fs) for b in seeds_from_scan(next(scans))]
        if a.wide:  # extra seeds from a scan to the window edge; the inner seeds above stay unchanged
            base += [(b, fs) for b in seeds_from_scan(next(scans), nbest=2, radii=(300, 420, 520))]
    if not a.powell:
        # direct grid for faint wide companions, which the per-transit scans miss when the LSF mismatch
        # dominates the per-transit chi2 (e.g. hosts redder than the templates)
        # --wide adds its own two picks from the outer radii, so the inner seeds stay as without it
        for radii in ((50, 75, 100, 140, 190),) + (((250, 350, 450, 530),) if a.wide else ()):
            cand = sorted((chi2(np.r_[r0 * np.sin(np.radians(p0)), r0 * np.cos(np.radians(p0)), 0, 0, 0.1,
                                      [0, 0] if a.quad else []]), r0, p0)
                          for r0 in radii for p0 in range(0, 360, 30))
            used = []
            for _, r0, p0 in cand:
                if all(abs((p0 - u + 180) % 360 - 180) > 45 for u in used):
                    used.append(p0)
                    base.append((np.r_[r0 * np.sin(np.radians(p0)), r0 * np.cos(np.radians(p0)), 0, 0], 0.1))
                if len(used) == 2:
                    break
    seed_summary = f"seed stage ({time.time() - t1:.0f}s): " + "; ".join(f"f={fs}: ({b[0]:.0f},{b[1]:.0f}; {b[2]:.0f},{b[3]:.0f})" for b, fs in base)
    print(seed_summary)


def fit_model(out):
    npar = 7 if a.quad else 5
    starts = []
    for b, fv in base:
        for sgn in (1, -1):
            q0 = np.r_[sgn * np.asarray(b[:4]), fv]
            starts.append(np.r_[q0, [0, 0]] if a.quad else q0)
    fit = fit_powell if a.powell else fit_lm
    sols = []
    for q0 in starts:
        if not a.powell and any(min(np.hypot(*(q0[:2] - z[1][:2])), 1e9) < 5 for z in sols):
            continue  # seed already on a converged solution
        r = fit(q0)
        sols.append((r.fun, r.x, getattr(r, "x0", None), r.success))
        print(f"  start {np.round(q0[:2]).astype(int)} -> {np.round(r.x, 1)}  chi2 {r.fun:.0f}  nfev {getattr(r, 'nfev_total', r.nfev)}", flush=True)
    sols.sort(key=lambda z: z[0])
    chi_b, q, X0B, _ = sols[0]
    if not a.powell:
        # start from the mirror of the best solution (components' roles swapped, f <= 1). If it ends lower, it is the
        # better solution: adopt it and look at its own mirror (once more); every converged solution stays a candidate
        for _ in range(2):
            rm = fit_lm(np.r_[-q[:4], min(q[4], 0.95), -q[5:]], fle1=True)
            sols.append((rm.fun, rm.x, getattr(rm, "x0", None), rm.success))
            sols.sort(key=lambda z: z[0])
            if sols[0][0] >= chi_b - 1e-6:
                break
            print(f"  mirror start found a better solution: chi2 {chi_b:.0f} -> {sols[0][0]:.0f}", flush=True)
            chi_b, q, X0B, _ = sols[0]
    # single-star chi2 with the same profiling as the pair fit (cold, or Gauss-Newton from the best-fit x0)
    # (per window the lower of cold and warm profiling, as for the pair fit; a warm start from a far-out companion
    # solution can fail, so the cold one is always computed too)
    single = single_cold
    if X0B is not None:
        warm = np.sum(window_model(np.zeros(NW), 0.0, x0_init=X0B) ** 2 * W2, axis=1)
        single = np.where(warm < single_cold, warm, single_cold)
    chi_single = float(np.sum(single))
    # best solution that ends in the opposite orientation (A/B ambiguity); NaN if no fit ended there
    opp = [z for z in sols if (z[1][0] * q[0] + z[1][1] * q[1]) < 0]
    chi_m = min(z[0] for z in opp) if opp else np.nan
    chi_alt, alt, alt_rms = alternative(q, sols, np.bincount(TID, TAU) / np.bincount(TID))
    dof = P.size - npar - 2 * NW
    e, er, epa = formal_errors(chi2, q, chi_b, dof)
    rho = np.hypot(q[0], q[1]); pa = np.degrees(np.arctan2(q[0], q[1])) % 360
    print(f"\nchi2: single {chi_single:.0f}, pair {chi_b:.0f} (best opposite orientation {chi_m:.0f}, dchi2 {chi_m - chi_b:.1f}), "
          f"dof {dof}, chi2/dof {chi_b / dof:.2f}  ({time.time() - t0:.0f}s)")
    names = ["dra*", "ddec", "mu_ra*", "mu_dec", "f"] + (["acc_ra*", "acc_dec"] if a.quad else [])
    for n, v, s_ in zip(names, q, e):
        print(f"  {n:8s} = {v:8.2f} ± {s_:.2f}")
    print(f"  at {TREF:.2f}: rho = {rho:.1f} ± {er:.1f} mas, PA = {pa:.1f} ± {epa:.1f} deg")

    boot = []
    if a.nboot:
        rng = np.random.default_rng(1)
        for b in range(a.nboot):
            cnt = np.bincount(rng.integers(0, len(utid), len(utid)), minlength=len(utid))
            boot.append(fit(q.copy(), cnt[TID].astype(float)).x)
        boot = np.array(boot)
        eb = 1.4826 * np.median(np.abs(boot - np.median(boot, axis=0)), axis=0)
        es = np.std(boot, axis=0, ddof=1)
        n_mirror = int(np.sum(boot[:, 0] * q[0] + boot[:, 1] * q[1] < 0))  # resamples that jumped to the mirror
        print("  bootstrap (robust) errors: " + ", ".join(f"{n} {s_:.2f}" for n, s_ in zip(names, eb)))
        print("  bootstrap std:             " + ", ".join(f"{n} {s_:.2f}" for n, s_ in zip(names, es)) + f"   (mirror jumps {n_mirror})")

    orb = None
    if a.orb6:
        spec = importlib.util.spec_from_file_location("orb6", Path(__file__).parent / "orb6.py")
        orb6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(orb6)
        ot = orb6.parse("data/orb6orbits.txt")
        ot = ot[[n.replace(" ", "") == a.orb6.replace(" ", "") for n in ot["name"]]]
        ot = ot[np.argmax(np.nan_to_num(ot["last"]))]  # several published orbits: take the most recent data

        def orb(y):
            r_, p_ = orb6.rho_theta({k: np.full(np.size(y), ot[k]) for k in ("P", "T0", "e", "omega", "Node", "i", "a")}, np.atleast_1d(y))
            return 1000 * r_ * np.sin(np.deg2rad(p_)), 1000 * r_ * np.cos(np.deg2rad(p_))

        ox, oy = orb(np.array([TREF - 0.5, TREF, TREF + 0.5]))
        print(f"ORB6 {a.orb6} at {TREF:.2f}: dra*={ox[1]:.1f} ddec={oy[1]:.1f}  rho={np.hypot(ox[1], oy[1]):.1f} PA={np.degrees(np.arctan2(ox[1], oy[1])) % 360:.1f}"
              f"   motion {ox[2] - ox[0]:.1f}, {oy[2] - oy[0]:.1f} mas/yr   (ORB6 PA has its own 180° ambiguity)")

    chi_orb = np.nan
    if orb:
        # model-independent check: companion exactly on the ORB6 track at every transit epoch (either
        # orientation), only f free -> does the published orbit describe the epoch images?
        from scipy.optimize import minimize_scalar
        YRS = TAU + TREF
        oxw, oyw = orb(YRS)
        best_o = []
        for sgn in (1, -1):
            wsep_o = sgn * (oxw * S + oyw * C)
            r_ = minimize_scalar(lambda ff: float(np.sum(profiled_chi2(wsep_o, ff, X0B))), bounds=(0.02, 1.0), method="bounded")
            best_o.append((r_.fun, r_.x))
        chi_orb, f_orb = min(best_o)
        print(f"ORB6 track (f={f_orb:.2f}): chi2 {chi_orb:.0f}  vs best fit {chi_b:.0f}  (d = {chi_orb - chi_b:.0f})")

    # --- plot: relative orbit on the sky
    def plot():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        yy = np.linspace(2014.7, 2020.0, 50)
        tau = yy - TREF
        gx = q[0] + q[2] * tau + (0.5 * q[5] * tau**2 if a.quad else 0)
        gy = q[1] + q[3] * tau + (0.5 * q[6] * tau**2 if a.quad else 0)
        for sgn, lab in ((1, "Gaia epoch images 2014.7–2020"), (-1, "mirror (A/B swapped)")):
            ax.plot(sgn * gx, sgn * gy, "C0-" if sgn > 0 else "C0:", lw=2 if sgn > 0 else 1, label=lab)
        ax.plot(q[0], q[1], "C0o")
        if len(boot):
            ax.plot(boot[:, 0], boot[:, 1], "C0.", ms=2, alpha=0.5)
        if orb:
            Y = np.linspace(1990, 2030, 400); X_, Y_ = orb(Y)
            ax.plot(X_, Y_, "k-", lw=0.6, label="ORB6 orbit")
            X2, Y2 = orb(yy); ax.plot(X2, Y2, "k-", lw=2.5, alpha=0.4, label="ORB6 during Gaia")
            ax.plot(-X2, -Y2, "k:", lw=1)
        ax.plot(0, 0, "k*", ms=10)
        ax.set_aspect("equal"); ax.invert_xaxis()
        ax.set_xlabel("Δα* [mas]  (E left)"); ax.set_ylabel("Δδ [mas]")
        ax.legend(fontsize=8); ax.set_title(f"{out.name} {a.orb6 or ''}\nρ={rho:.1f}±{er:.1f} mas  PA={pa:.1f}±{epa:.1f}°  f={q[4]:.2f}", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{out}_joint.png", dpi=110)
        print(f"wrote {out}_joint.png  ({time.time() - t0:.0f}s)")


    if not a.noplot:
        plot()

    row = dict(target=out.name, orb6=a.orb6 or "", tref=TREF, n_win=len(wins), n_tr=len(utid), chi2_single=chi_single, chi2=chi_b,
               chi2_opp=chi_m, chi2_orb6track=chi_orb, dof=dof, rho=rho, e_rho=er, pa=pa, e_pa=epa)
    for n, v, s_ in zip(names, q, e):
        row[n] = v; row["e_" + n] = s_
    row.update(chi2_alt=chi_alt, alt_rms=alt_rms)
    row.update({"alt_" + name: v for name, v in zip(names, alt)})
    if cuts:
        row.update(window_g=a.g, n_drop_gate=rejected["gate"], n_drop_sat=rejected["sat"], n_drop_shape=rejected["shape"])
    if orb:
        ox, oy = orb(np.array([TREF - 0.5, TREF, TREF + 0.5]))
        row.update(orb_dra=ox[1], orb_ddec=oy[1], orb_mura=ox[2] - ox[0], orb_mudec=oy[2] - oy[0],
                   orb_rho=np.hypot(ox[1], oy[1]), orb_pa=np.degrees(np.arctan2(ox[1], oy[1])) % 360)
    if len(boot):
        mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v))))
        for n, s_ in zip(names, eb):
            row["eb_" + n] = s_
        rb = np.hypot(boot[:, 0], boot[:, 1])
        pb = (np.degrees(np.arctan2(boot[:, 0], boot[:, 1])) - pa + 180) % 360 - 180
        row.update(eb_rho=mad(rb), eb_pa=mad(pb), n_boot=len(boot), n_boot_mirror=n_mirror,
                   es_rho=float(np.std(rb, ddof=1)), es_pa=float(np.std(pb, ddof=1)))
        for n, s_ in zip(names, es):
            row["es_" + n] = s_
    Table(rows=[row]).write(f"{out}_joint.ecsv", overwrite=True)


if not a.also_quad:
    fit_model(out)
else:
    # Each model keeps its own solutions, mirror checks, errors, log and failure status.
    failed = False
    try:
        fit_model(out)
    except Exception:
        traceback.print_exc()
        failed = True
    a.quad = True
    a.also_quad.mkdir(parents=True, exist_ok=True)
    with (a.also_quad / f"{out.name}.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
        print(summary)
        if not a.start:
            print(seed_summary)
        try:
            fit_model(a.also_quad / out.name)
        except Exception:
            traceback.print_exc()
            failed = True
    if failed:
        sys.exit(1)
