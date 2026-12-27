"""Pair fit to the 1-D windows of a star with G > 13 (joint_fit.py takes only the 2-D windows of brighter stars).

    uv run scripts/fit_1d.py STAR.parquet --g 17.7 --bp-rp 1.1 [--orbit] [--out DIR]     # images from scripts/dza.py EpochImage

chi2 of every window is tabulated once over projected separation w and flux ratio f, with the position, flux and background of the window free; summed per transit, the tables make every motion model a lookup. They serve to find the minima; the final fit of each model is a Levenberg-Marquardt fit to the windows themselves.
Models: static, linear, quadratic and, with --orbit, Keplerian motion of the fainter star relative to the brighter one (dra*, ddec [mas] at TREF = 2017.5; linear motion [mas/yr]).
Writes STAR_fit1d.ecsv (one row per model). Errors are formal; in injections with a slightly different LSF the true ones were 1.5 (G = 19) to 3 times (G < 17) larger. The LSF is lsf/v2/gaia_dr4_empirical_lsf_v2_1d.fits. Whether a gain means a detection is for the nulls to say (scripts/faint_inject.py).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
from lsf_1d import FILE, LSF1D, NOISE, rate, rows_to_windows  # noqa: E402

STEP, NW, NB = 3.0, 120, 20  # grid of x0 and w [mas]; |w| <= 360; x0 within 60 mas of where either star would be on the peak
WG = STEP * np.arange(-NW, NW + 1)
VERSION = 2  # of the fits, for caches; 2: final fit to the windows, continuous tables (1 left f on the boundaries of its interpolation)
FG = np.array([0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
TREF = 2017.5
NPAR = {"static": 3, "linear": 5, "quad": 7, "orbit": 8}


def signature():
    """Fits made with another fitter version or LSF file must not be mixed."""
    import hashlib
    return f"{VERSION}-{hashlib.md5(FILE.read_bytes()).hexdigest()[:10]}"


def read(path, g, bp_rp):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist(); s = {r["source_id"] for r in rows}
    return rows_to_windows(rows, dict.fromkeys(s, g), dict.fromkeys(s, bp_rp))


def weights(o):
    """Inverse variance of the samples; F, A and B (window flux and noise coefficients) are given for 2-D windows only (bright_candidates.py)."""
    P = np.nan_to_num(o["P"]); A, B = (o["A"][:, None], o["B"][:, None]) if "A" in o else NOISE; return np.isfinite(o["P"]) / (np.clip(P, 1, None) + 25 + (A * P) ** 2 + (B * (o["F"] if "F" in o else rate(o["G"]))[:, None]) ** 2)


def tables(o, lib):
    """chi2[window, w, f], and chi2 of a single star per window."""
    X, P = np.nan_to_num(o["X"]), np.nan_to_num(o["P"]); good = np.isfinite(o["P"]); T, V = lib.profiles(o), weights(o)
    n, m = np.arange(-NW, NW + 1), np.arange(-NB, NB + 1); ext = np.arange(-NW - NB, NW + NB + 1); e0 = ext[0]
    k0 = np.stack([np.broadcast_to(m[:, None], (len(m), len(n))), m[:, None] - n[None]]) - e0; k1 = k0 + n; ok = (k1 >= 0) & (k1 < len(ext)) & (k0 >= 0) & (k0 < len(ext)); k0, k1 = np.clip(k0, 0, len(ext) - 1), np.clip(k1, 0, len(ext) - 1)
    dx, out, one = lib.x[1] - lib.x[0], np.empty((len(P), len(n), len(FG)), "f4"), np.empty(len(P))

    def lowest(c):  # parabola through the smallest value along axis -2
        i = c.argmin(-2); j = np.clip(i, 1, c.shape[-2] - 2); y0, y1, y2 = (np.take_along_axis(c, (j + d)[..., None, :], -2)[..., 0, :] for d in (-1, 0, 1)); h = y0 - 2 * y1 + y2
        return np.where((i == j) & (h > 1e-6) & (h < 1e12), y1 - (y0 - y2) ** 2 / (8 * np.where(h > 1e-6, h, 1)), c.min(-2))

    for i in range(len(P)):
        s = good[i]; v, p, x = V[i, s], P[i, s], X[i, s] - X[i, P[i].argmax()]
        l = np.interp((x[None] - STEP * ext[:, None]).ravel(), lib.x, T[i], left=0, right=0).reshape(len(ext), -1)
        pm = v @ p / v.sum(); l = l - (l @ v)[:, None] / v.sum(); a = l @ (v * (p - pm)); H = (l * v) @ l.T; d = np.diag(H); pp = v @ (p - pm) ** 2
        c = pp - np.clip(a, 0, None) ** 2 / (d + 1e-30); one[i] = lowest(c[NW:-NW][:, None])[0]
        a0, a1, h0, h1, h01 = a[k0], a[k1], d[k0], d[k1], H[k0, k1]
        for j, f in enumerate(FG):
            c = np.where(ok, pp - np.clip(a0 + f * a1, 0, None) ** 2 / (h0 + 2 * f * h01 + f * f * h1 + 1e-30), 1e15); out[i, :, j] = lowest(c).min(0)
    return out, one


class Star:
    def __init__(self, o, lib):
        T, one = tables(o, lib); dof = o["n"] - 5
        keep = np.minimum(T.min((1, 2)), one) < 5 * dof + 10  # neither a single star nor any pair fits: cosmic ray, neighbour
        self.nwin, self.dropped = int(keep.sum()), int((~keep).sum())
        t, k = np.unique(o["tid"][keep], return_inverse=True); self.tid, nt = t, len(t)
        self.T = np.zeros((nt,) + T.shape[1:]); np.add.at(self.T, k, T[keep].astype(float)); self.dof = int((o["n"][keep] - 3).sum())
        th = np.deg2rad(o["th"][keep]); mean = lambda v: np.bincount(k, v) / np.bincount(k); self.wS, self.wC, self.wt = np.sin(th), np.cos(th), o["year"][keep] - TREF; self.S, self.C, self.t = mean(self.wS), mean(self.wC), mean(self.wt); self.r = np.arange(nt)
        o = {k: v[keep] for k, v in o.items()}; self.X, self.P, self.V = np.nan_to_num(o["X"], nan=1e5), np.nan_to_num(o["P"]), weights(o); self.L = lib.profiles(o); self.x, self.dx = lib.x[0], lib.x[1] - lib.x[0]; self.D = np.gradient(self.L, self.dx, axis=1)
        self.pk = self.X[np.arange(len(self.P)), self.P.argmax(1)]; self.single = self.windows(np.zeros(self.nwin), 0.0)[0]

    def chi2(self, w, f):
        """From the tables, per transit; continuous with its first derivative in w and f (Catmull-Rom)."""
        wc = np.clip(w, WG[1], WG[-3]); g = (wc - WG[0]) / STEP; i = g.astype(int); x = g - i; h = node_weights(f); P = [self.T[self.r, i + k] @ h for k in (-1, 0, 1, 2)]
        return np.clip(P[1] + 0.5 * x * (P[2] - P[0] + x * (2 * P[0] - 5 * P[1] + 4 * P[2] - P[3] + x * (3 * (P[1] - P[2]) + P[3] - P[0]))), 1e-6, None) + 5 * (np.abs(w) - np.abs(wc))

    def windows(self, w, f):
        """From the windows themselves: chi2, whitened residuals and their derivatives in w and f, with position, flux and background of each window at their optimum and projected out."""
        X, P, V, n = self.X, self.P, self.V, np.arange(self.nwin); base = n * self.L.shape[1]; top = self.L.shape[1] - 1.001

        def lk(u, *T):  # as lsf_1d.look, for several tables at once
            g = np.clip((u - self.x) / self.dx, 0, top); i = g.astype(np.intp); y = g - i; i += base.reshape(-1, *[1] * (u.ndim - 1)); o = [t.take(i) for t in T]; i += 1; return [a + (t.take(i) - a) * y for a, t in zip(o, T)]

        m = 10.0 * np.arange(-6, 7); c = np.concatenate([self.pk[:, None] + m, (self.pk - w)[:, None] + m] if f else [self.pk[:, None] + m], 1); u = X[:, None] - c[..., None]  # either star, or their blend, is on the peak
        l = lk(u, self.L)[0]; l = l + f * lk(u - w[:, None, None], self.L)[0] if f else l; s = V.sum(1); y = P - ((V * P).sum(1) / s)[:, None]; l0 = (l @ V[..., None])[..., 0] / s[:, None]
        a = (l @ (V * y)[..., None])[..., 0]; h = ((l * l) @ V[..., None])[..., 0] - l0**2 * s[:, None]; x0 = c[n, (np.clip(a, 0, None) ** 2 / np.maximum(h, 1e-30)).argmax(1)]; q = np.sqrt(V)
        for it in range(8):
            u = X - x0[:, None]; (l1, d1), (l2, d2) = lk(u, self.L, self.D), lk(u - w[:, None], self.L, self.D); M, dM = (l1 + f * l2) / (1 + f), (d1 + f * d2) / (1 + f)
            Mq, Pq = M * q, P * q; a00, a01, a11, b0, b1 = (Mq * Mq).sum(1), (Mq * q).sum(1), s, (Mq * Pq).sum(1), (q * Pq).sum(1); det = a00 * a11 - a01**2; fl, bk = (a11 * b0 - a01 * b1) / det, (a00 * b1 - a01 * b0) / det
            r = Mq * fl[:, None] + q * bk[:, None] - Pq; J = np.stack([Mq, q, -dM * fl[:, None] * q], -1); N = J.transpose(0, 2, 1) @ J + 1e-9 * np.eye(3); step = np.linalg.solve(N, (J.transpose(0, 2, 1) @ r[..., None]))[:, 2, 0]
            if it == 7 or np.abs(step).max() < 0.01:
                break
            x0 = x0 - np.clip(step, -10, 10)
        fb = fl[:, None]
        out = lambda v: v - np.einsum("wsi,wi->ws", J, np.linalg.solve(N, np.einsum("wsi,ws->wi", J, v)[..., None])[..., 0]); F = fb * q
        return (r * r).sum(), r, out(-f * d2 / (1 + f) * F), out((l2 - l1) / (1 + f) ** 2 * F)

    def w(self, model, q, each=False):
        """Projected separation per transit, or per window (each)."""
        S, C, t = (self.wS, self.wC, self.wt) if each else (self.S, self.C, self.t)
        if model == "orbit":  # ln P [yr], e, T0 - TREF [yr], Thiele-Innes A B F G
            x, y = kepler(np.exp(q[0]), 0.95 / (1 + np.exp(-q[1])), q[2], t); return (q[4] * x + q[6] * y) * S + (q[3] * x + q[5] * y) * C
        t = [1, t, t**2 / 2][:len(q) // 2]; return sum(a * v for a, v in zip(q[0::2], t)) * S + sum(a * v for a, v in zip(q[1::2], t)) * C


def node_weights(f):
    """Weights of the values at FG for a cubic in f with continuous slope."""
    n, h = len(FG), np.zeros(len(FG)); j = int(np.clip(np.searchsorted(FG, f) - 1, 0, n - 2)); d = FG[j + 1] - FG[j]; x = (f - FG[j]) / d
    h[j] += (1 + 2 * x) * (1 - x) ** 2; h[j + 1] += x * x * (3 - 2 * x)
    for i, c in ((j, x * (1 - x) ** 2 * d), (j + 1, x * x * (x - 1) * d)):
        a, b = max(i - 1, 0), min(i + 1, n - 1); h[b] += c / (FG[b] - FG[a]); h[a] -= c / (FG[b] - FG[a])
    return h


def kepler(P, e, tp, t):
    M = 2 * np.pi * (t - tp) / P; E = M + e * np.sin(M)
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)


def ratio(z):
    return FG[0] + (1 - FG[0]) / (1 + np.exp(-z))


def logit(f):
    u = (np.clip(f, FG[0] + 1e-3, 0.995) - FG[0]) / (1 - FG[0]); return np.log(u / (1 - u))


SCALE = {"static": [2, 2, 0.2], "linear": [2, 2, 1, 1, 0.2], "quad": [2, 2, 1, 1, 1, 1, 0.2], "orbit": [0.02, 0.1, 0.05, 2, 2, 2, 2, 0.2]}


def final(s, model, q, itmax=40):
    """Levenberg-Marquardt on the windows. Returns chi2, parameters, covariance (NaN if singular)."""
    sc, q, lam = np.array(SCALE[model]), np.array(q, float), 1e-3; q[-1] = np.clip(q[-1], -9, 9)

    def evaluate(q):
        f = ratio(q[-1]); c, r, jw, jf = s.windows(s.w(model, q[:-1], True), f); J = []
        for i in range(len(q) - 1):
            e = np.zeros(len(q) - 1); e[i] = 0.01 * sc[i]; J.append(jw * ((s.w(model, q[:-1] + e, True) - s.w(model, q[:-1] - e, True)) / (2 * e[i]))[:, None])
        J.append(jf * (f - FG[0]) * (1 - f) / (1 - FG[0])); J = np.array(J).reshape(len(q), -1); return c, J @ J.T, J @ r.ravel()

    c, H, g = evaluate(q)
    for _ in range(itmax):
        step = -np.linalg.solve(H + np.diag(lam * np.diag(H) + 1e-9), g); step *= min(1, 1 / max(np.abs(step / (30 * sc)).max(), 1e-9)); new = q + step; new[-1] = np.clip(new[-1], -9, 9); n = evaluate(new)
        if n[0] < c:
            done = c - n[0] < 1e-3; q, (c, H, g), lam = new, n, lam / 5
            if done:
                break
        else:
            lam *= 8
            if lam > 1e6:
                break
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.full(H.shape, np.nan)
    return c, q, cov if (np.diag(cov) > 0).all() else np.full(H.shape, np.nan)


def solve(s, model, starts, best=3):
    """Lowest chi2 from the starts: least squares on the tables, then the final fit of the best few that differ."""
    sc = np.array(SCALE[model]); r = []
    for q in starts:
        try:
            z = least_squares(lambda x: np.sqrt(s.chi2(s.w(model, x[:-1]), ratio(x[-1]))), q, x_scale=10 * sc, max_nfev=40); r.append((2 * z.cost, z.x))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    r.sort(key=lambda z: z[0]); o = []
    for _, q in r:
        if all(np.abs((q - p) / sc).max() > 2 for p in o):
            o.append(q)
        if len(o) == best:
            break
    return min((final(s, model, q) for q in o), key=lambda z: z[0])


def seeds(s, rng, n=6000, keep=8):
    """Best of many random linear motions, apart from each other."""
    r, a, v, b = 10 ** rng.uniform(1.2, 2.53, n), rng.uniform(0, 2 * np.pi, n), rng.exponential(8, n) * (rng.random(n) > 0.4), rng.uniform(0, 2 * np.pi, n)
    q = np.c_[r * np.sin(a), r * np.cos(a), v * np.sin(b), v * np.cos(b)]; w = (q[:, :1] + q[:, 2:3] * s.t) * s.S + (q[:, 1:2] + q[:, 3:] * s.t) * s.C
    i = np.clip(np.rint((w - WG[0]) / STEP).astype(int), 0, len(WG) - 1); c = s.T[s.r[None], i].sum(1); j = c.argmin(1); c = c.min(1); o = []
    for k in np.argsort(c):
        if all(np.hypot(*(q[k, :2] - p[:2])) > 12 for p in o):
            o.append(np.r_[q[k], logit(FG[j[k]])])
        if len(o) == keep:
            return o
    return o


def fit(s, models=("static", "linear", "quad"), seed=0):
    rng = np.random.default_rng(seed); q0 = seeds(s, rng); o = {}
    if "static" in models:
        o["static"] = solve(s, "static", [q[[0, 1, 4]] for q in q0])
    if {"linear", "quad"} & set(models):
        o["linear"] = solve(s, "linear", q0 + [np.r_[-q[:4], q[4]] for q in q0[:2]])
    if "quad" in models:
        q = o["linear"][1]; o["quad"] = solve(s, "quad", [np.r_[p[:4], a, p[4]] for p in (q, np.r_[-q[:4], q[4]], *q0[:4]) for a in ((0, 0), rng.normal(0, 10, 2))])
    if "orbit" in models:
        o["orbit"] = orbit(s, rng)
    return o


def orbit(s, rng, n=40, periods=(1.5, 2, 2.7, 3.5, 4.5, 6, 8, 12, 20)):
    r = []
    for P in periods:
        st = []
        for _ in range(n):
            a, ci, O, w, e = 10 ** rng.uniform(1.5, 2.4), rng.uniform(-1, 1), *rng.uniform(0, 2 * np.pi, 2), rng.normal(-1, 1)
            A, B = a * (np.cos(w) * np.cos(O) - np.sin(w) * np.sin(O) * ci), a * (np.cos(w) * np.sin(O) + np.sin(w) * np.cos(O) * ci); F, G = a * (-np.sin(w) * np.cos(O) - np.cos(w) * np.sin(O) * ci), a * (-np.sin(w) * np.sin(O) + np.cos(w) * np.cos(O) * ci)
            st.append(np.r_[np.log(P), e, rng.uniform(-P / 2, P / 2), A, B, F, G, logit(rng.choice([0.3, 0.6, 0.9]))])
        st.sort(key=lambda q: s.chi2(s.w("orbit", q[:-1]), ratio(q[-1])).sum()); r.append(solve(s, "orbit", st[:12], best=1))
    q = min(r, key=lambda z: z[0])[1]; return solve(s, "orbit", [q, np.r_[q[:3], -q[3:7], q[7]], *(np.r_[q[:-1], logit(f)] for f in (0.3, 0.6, 0.9))])


def elements(q):
    """Campbell elements; omega and Omega turn together by 180 deg, so that Omega < 180 and the orbit stays the same."""
    A, B, F, G = q[3:7]; u, v = (A * A + B * B + F * F + G * G) / 2, A * G - B * F; a = np.sqrt(u + np.sqrt(max(u * u - v * v, 0))); p, m = np.arctan2(B - F, A + G), np.arctan2(-B - F, A - G)
    w, O = np.degrees((p + m) / 2), np.degrees((p - m) / 2) % 360; w, O = (w + 180, O - 180) if O >= 180 else (w, O)
    return dict(P_yr=np.exp(q[0]), e=0.95 / (1 + np.exp(-q[1])), T0=TREF + q[2], a=a, i=np.degrees(np.arccos(np.clip(v / a**2, -1, 1))), omega=w % 360, Omega=O)


def row(s, model, r):
    c, q, cov = r; f = ratio(q[-1]); e = np.sqrt(np.clip(np.diag(cov), 0, None)); o = dict(model=model, chi2=c, chi2_single=s.single, dof=s.dof - NPAR[model], nwin=s.nwin, ntransit=len(s.tid), dropped=s.dropped, gain=(s.single - c) / s.nwin, f=f, e_f=e[-1] * (f - FG[0]) * (1 - f) / (1 - FG[0]))
    if model == "orbit":
        x, y = kepler(np.exp(q[0]), elements(q)["e"], q[2], np.zeros(1)); o |= dict(dra=float(q[4] * x[0] + q[6] * y[0]), ddec=float(q[3] * x[0] + q[5] * y[0])) | elements(q)
    else:
        o |= dict(zip(("dra", "ddec", "mu_ra", "mu_dec", "acc_ra", "acc_dec"), q[:-1])) | dict(zip(("e_dra", "e_ddec"), e[:2]))
    return o | dict(rho=np.hypot(o["dra"], o["ddec"]), pa=np.degrees(np.arctan2(o["dra"], o["ddec"])) % 360)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("star", type=Path); ap.add_argument("--g", type=float, required=True); ap.add_argument("--bp-rp", type=float, required=True); ap.add_argument("--orbit", action="store_true"); ap.add_argument("--out", type=Path)
    a = ap.parse_args(); lib = LSF1D(); s = Star(read(a.star, a.g, a.bp_rp), lib); r = fit(s, ("static", "linear", "quad") + ("orbit",) * a.orbit)
    t = [row(s, m, x) for m, x in r.items()]; cols = list(dict.fromkeys(k for x in t for k in x)); t = Table({k: [x.get(k, np.nan) for x in t] for k in cols}); t.meta["LSF"] = " ".join(lib.lib.meta[k] for k in ("VERSION", "VARIANT", "CODE"))
    fn = (a.out or a.star.parent) / f"{a.star.stem}_fit1d.ecsv"; t.write(fn, overwrite=True)
    print(f"{s.nwin} windows, {len(s.tid)} transits, {s.dropped} windows dropped; single star chi2 {s.single:.0f} for {s.dof} dof")
    for x in t:
        print(" ".join([f"{x['model']:7s} chi2 {x['chi2']:.0f} gain/window {x['gain']:.2f} rho {x['rho']:.1f} PA {x['pa']:.1f} f {x['f']:.2f}"] + ([f"P {x['P_yr']:.2f} yr e {x['e']:.2f} a {x['a']:.1f} i {x['i']:.0f}"] if x["model"] == "orbit" else [])))


if __name__ == "__main__":
    main()
