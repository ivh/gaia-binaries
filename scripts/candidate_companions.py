"""Strong companions that the orbit test of the planet candidates misses: does one orbit explain images and epoch astrometry, or is there an inner orbit besides?

    DZA_MAX_MBPS=1.6 uv run scripts/candidate_companions.py fetch     # -> data/faint/epoch_astrometry/
    uv run scripts/candidate_companions.py run [N]                    # 3 processes, 1-2 min per star -> data/planet_candidates/companions/, resumable; N: only the first N stars
    uv run scripts/candidate_companions.py centroid                   # measures PART on the `agree` stars
    uv run scripts/candidate_companions.py table                      # -> data/planet_candidates/companions.ecsv, companion_numbers.json
    uv run scripts/candidate_companions.py figure                     # -> paper/figs/candidate_companions.pdf

Stars in selections/candidate_companions.ecsv: `missed` (69 red candidates, G = 13-17, expected size > 16 mas, not flagged, gain > 5) and `agree` (40 flagged pairs whose images agree with DR4).
One orbit (h1): the relative orbit of the images also moves the photocentre. Free besides the orbit are the mass fraction 0 < B < 1 and the five astrometric parameters; the total mass may differ from the assumed one by a factor of 3 without penalty. The centroid of the
partly resolved pair lies between the centre of light and that of a single star fitted with the mean LSF (PART); `linear` and `full` repeat the fit with these two extremes. Compared with a separate Kepler orbit in the astrometry (sep) and the images alone.
`gain2` = by how much an inner orbit besides that of the companion lowers chi2, astrometry plus images (scaled by inflate(G)^2). Its limit comes from the `agree` stars and the controls, not from chi2 statistics.
`excess` = what the shared orbit costs against the separate one, which does not know the companion: it can be negative and overlooks triples, whose misfit goes into the scale of the errors. Controls made of the 69 stars:
`turned`: their DR4 orbit replaced by that of a random red candidate with the same amplitude, in random orientation and phase; `triple`: the same, and the companion of the images moves the photocentre as an outer star.
"""
import json
import os
import sys
import time

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import candidate_orbits as C  # noqa: E402
import fit_1d as F  # noqa: E402

LIST, EA, OUT = C.ROOT / "selections/candidate_companions.ecsv", C.ROOT / "data/faint/epoch_astrometry", C.D / "companions"
VERSION, PASS, NRANDOM = 3, 50, 3  # PASS: set on the controls
PERIODS = (2.7, 4.5, 6, 9, 14, 25)
WG, BG = np.linspace(-400, 400, 81), np.linspace(0.02, 0.98, 25)
PART = 0.48  # +- 0.04, measured on the `agree` stars by `centroid`; the differences between the LSFs of single windows do not show up in the astrometry at all (0.0-0.07)
light = lambda b: b / (1 - b)


def astrometry(path):
    """AF observations used by AGIS: time from 2017.5 [yr], position [mas], error, scan angle, parallax factor."""
    import pyarrow.parquet as pq
    o = []
    for r in pq.read_table(path).to_pylist():
        if r["parallax_factor_al"] is None:
            continue
        t, x, e, a = (np.array([np.nan if v is None else v for v in r[k][1:]], float) for k in ("obs_time_tcb", "centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle"))
        for i in np.flatnonzero(np.array([bool(v) for v in r["used_by_agis_al"][1:]]) & np.isfinite(x * e * a * t) & (e > 0) & (np.abs(x) < 2000)):
            o.append((2010 + t[i] * 1e-9 / 86400 / 365.25 - F.TREF, x[i], np.hypot(e[i], 0.05), np.radians(a[i]), r["parallax_factor_al"]))
    t, y, e, a, pf = np.array(o).T; return SimpleNamespace(t=t, y=y, e=e, S=np.sin(a), C=np.cos(a), pf=pf, wt=t, wS=np.sin(a), wC=np.cos(a))


class Centroid:
    """Centroid of the blend relative to star 1: centre of light plus `part` of the further shift that the mean LSF of the star predicts for a single-star fit."""

    def __init__(self, o, lib, part=PART):
        L = lib.profiles(o).mean(0); dx = lib.x[1] - lib.x[0]; n = int(np.median(np.isfinite(o["P"]).sum(1))); g = (np.arange(n) - (n - 1) / 2) * 58.9; m = np.repeat(L[None], len(WG), 0); self.part = part
        q = SimpleNamespace(X=np.repeat(g[None], len(WG), 0), pk=np.zeros(len(WG)), L=m, D=np.gradient(m, dx, axis=1), x=lib.x[0], dx=dx); self.table = RegularGridInterpolator((BG, WG), np.array([C.centroids(q, WG, light(b)) - b * WG for b in BG]), bounds_error=False, fill_value=None)

    def further(self, w, b):
        return self.table(np.c_[np.full(len(w), b), np.clip(w, -400, 400)])

    def __call__(self, w, b):
        return b * w + self.part * self.further(w, b)


def proj(A, y):
    q = np.linalg.lstsq(A, y, rcond=None)[0]; return y - A @ q, q


def five(a):
    return np.c_[a.S, a.C, a.pf, a.S * a.t, a.C * a.t]


def joint(s, a, cen, x, soft, plx, mass, itmax=30):
    """Levenberg-Marquardt for one orbit in images and astrometry; x as candidate_orbits.by_thiele_innes. Mass fraction and astrometric parameters are at their optimum."""
    N = five(a) / a.e[:, None]; st = C.STEP_FREE; lam = 1e-3; x = np.array(x, float)

    def lnmass(x):
        return 3 * np.log(F.elements(np.r_[x[:7], 0])["a"] / plx) - 2 * x[0] - np.log(mass)

    def wall(x):
        m = lnmass(x); return np.sign(m) * max(abs(m) - np.log(3), 0) / 0.1

    def value(x):
        c, r, jw, jf = s.windows(C.by_thiele_innes(x, s), light(x[7])); w = C.by_thiele_innes(x, a); y = (a.y - cen(w, x[7])) / a.e; A = np.c_[N, -w / a.e]; ra, q = proj(A, y)
        if not 0.02 <= q[5] <= 0.98:
            q5 = np.clip(q[5], 0.02, 0.98); A = N; ra, q = proj(N, y + q5 * w / a.e); q = np.r_[q, q5]
        J, K, G = [], [], []
        for i in range(8):
            d = np.zeros(8); d[i] = 0.01 * st[i]; h = 2 * d[i]; J.append(jw * ((C.by_thiele_innes(x + d, s) - C.by_thiele_innes(x - d, s)) / h)[:, None] if i < 7 else jf / (1 - x[7]) ** 2)
            wp, wm = C.by_thiele_innes(x + d, a), C.by_thiele_innes(x - d, a); K.append(proj(A, -(cen(wp, x[7] + d[7]) - cen(wm, x[7] - d[7]) - q[5] * (wp - wm)) / h / a.e)[0]); G.append((wall(x + d) - wall(x - d)) / h)
        J, K, G, u = np.array(J).reshape(8, -1), np.array(K), np.array(G), wall(x); return c / soft**2 + ra @ ra + u * u, J @ J.T / soft**2 + K @ K.T + np.outer(G, G), J @ r.ravel() / soft**2 + K @ ra + G * u, c, ra @ ra, q[5]

    v = value(x)
    for _ in range(itmax):
        d = -np.linalg.solve(v[1] + np.diag(lam * np.diag(v[1]) + 1e-12), v[2]); d *= min(1, 1 / max(np.abs(d / (15 * st)).max(), 1e-9)); n = x + d; n[7] = np.clip(n[7], 0.02, 0.98); u = value(n)
        if u[0] < v[0]:
            done = v[0] - u[0] < 1e-2; x, v, lam = n, u, lam / 5
            if done:
                break
        else:
            lam *= 8
            if lam > 1e8:
                break
    return dict(x=x, total=v[0], img=v[3], ast=v[4], B=float(v[5]), lnm=float(lnmass(x)))


def separate(a, P0, more=None, shift=0.0):
    """Best Kepler orbit in the astrometry, alone or besides the columns `more` and a known shift: chi2, period."""
    A0, y = (five(a) if more is None else np.c_[five(a), more]) / a.e[:, None], (a.y - shift) / a.e

    def design(q):
        X, Y = F.kepler(np.exp(q[0]), 0.95 / (1 + np.exp(-q[1])), q[2], a.t); return np.c_[A0, np.c_[a.S * X, a.C * X, a.S * Y, a.C * Y] / a.e[:, None]]

    P = np.exp(np.linspace(np.log(0.1), np.log(7), 160)); c = [np.sum(proj(np.c_[A0, np.c_[a.S * np.cos(h), a.C * np.cos(h), a.S * np.sin(h), a.C * np.sin(h)] / a.e[:, None]], y)[0] ** 2) for h in (2 * np.pi * a.t / p for p in P)]; r = []
    for p in (P0, *P[np.argsort(c)[:3]]):
        for e in (-2.0, 0.3):
            for ph in (0, 0.33, 0.66):
                try:
                    z = least_squares(lambda q: proj(design(q), y)[0], [np.log(p), e, ph * p], x_scale=[0.05, 0.5, 0.1 * p], max_nfev=40); r.append((2 * z.cost, z.x))
                except (ValueError, np.linalg.LinAlgError):
                    continue
    c, q = min(r, key=lambda z: z[0]); return c, float(np.exp(q[0]))


def test(s, a, cen, orb, starts, img, soft, mass):
    """Shared against separate orbit for one set of astrometric data."""
    a = SimpleNamespace(**vars(a)); a.e = a.e.copy(); c, P = separate(a, orb["x"][5]); a.e *= np.sqrt(c / (len(a.y) - 12)); r = proj(np.c_[five(a), a.S * a.t**2, a.C * a.t**2, a.S * a.t**3, a.C * a.t**3] / a.e[:, None], a.y / a.e)[0]
    k = np.abs(r) < max(6, 6 * np.median(np.abs(r))); a = SimpleNamespace(**{n: x[k] for n, x in vars(a).items()}); c, P = separate(a, orb["x"][5]); a.e *= np.sqrt(c / (len(a.y) - 12)); n, fits = len(a.y), []
    for x in starts:
        try:
            fits.append(joint(s, a, cen, x, soft, orb["plx"], mass))
        except np.linalg.LinAlgError:
            continue
    h = min(fits, key=lambda z: z["total"]); zero = np.sum(proj(five(a) / a.e[:, None], a.y / a.e)[0] ** 2); x = h["x"]; el = F.elements(np.r_[x[:7], 0])
    return dict(nobs=n, sep_P=P, zero=float(zero), h1_ast=float(h["ast"]), h1_img=float(h["img"]), excess=float(h["ast"] - (n - 12) + (h["img"] - img) / soft**2), h1_P=float(np.exp(x[0])), h1_e=float(el["e"]), h1_a=float(el["a"]), h1_beta=float(x[7]), h1_B=h["B"], mass_ratio=float(np.exp(h["lnm"])), x=x.tolist())


def aligned(a, x, n=180):
    """Correlation of the image track with the astrometry, both without the five parameters, and the share of the turned tracks that do as well."""
    N = five(a) / a.e[:, None]; y = proj(N, a.y / a.e)[0]; r = []
    for t in np.pi * np.arange(n) / n:
        z = x.copy(); z[3], z[4], z[5], z[6] = x[3] * np.cos(t) - x[4] * np.sin(t), x[3] * np.sin(t) + x[4] * np.cos(t), x[5] * np.cos(t) - x[6] * np.sin(t), x[5] * np.sin(t) + x[6] * np.cos(t); w = proj(N, C.by_thiele_innes(z, a) / a.e)[0]; r.append(abs(w @ y) / np.sqrt((w @ w) * (y @ y)))
    return dict(corr=float(r[0]), corr_rank=float((np.array(r[1:]) >= r[0]).mean()))


def simulated(a, orb, x, cen, donors, rng):
    """The controls of one star; x: orbit of the images alone."""
    X = orb["x"]; own = C.track(X[5], X[4], X[6], C.thiele_innes(*X[:4]), a.S, a.C, a.t); N = five(a); amp = proj(N, own)[0].std(); w = C.by_thiele_innes(x, a); b = x[7]; q = light(b) ** (1 / 4.5); outer = cen(w, b) - q / (1 + q) * w; o = dict(turned=[], triple=[], inner_P=[])  # main-sequence mass ratio
    for _ in range(NRANDOM):
        while True:
            D = donors[rng.integers(len(donors))]; tr = C.track(D[5], D[4], rng.uniform(-0.5, 0.5) * D[5], C.thiele_innes(1, rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi), np.arccos(rng.uniform(-1, 1))), a.S, a.C, a.t); k = amp / max(proj(N, tr)[0].std(), 1e-9)
            if k < 20:  # mas; an orbit that hides in the five parameters is no candidate
                break
        for n, more in (("turned", 0), ("triple", outer)):
            z = SimpleNamespace(**vars(a)); z.y = a.y - own + k * tr + more; o[n].append(z)
        o["inner_P"].append(float(D[5]))
    return o


def second(a, cen, h, xi, img, soft, P0):
    """Gain of an inner orbit besides that of the companion, over the shared orbit h alone; errors scaled by the fit with both. The companion on its shared orbit or on that of the images alone (xi), whichever fits better."""
    a = SimpleNamespace(**vars(a)); a.e = a.e.copy(); cost = (h["h1_img"] - img) / soft**2; x = np.array(h["x"]); cand = [(x, cost), (np.array(xi), 0.0)]

    def both():
        o = []
        for z, c in cand:
            w = C.by_thiele_innes(z, a); v, P = separate(a, P0, w, cen(w, z[7])); o.append((v + c, v, P))
        return min(o)

    def shared():
        w = C.by_thiele_innes(x, a); return proj(five(a) / a.e[:, None], (a.y - cen(w, x[7]) + h["h1_B"] * w) / a.e)[0]

    r = shared(); k = np.abs(r) < max(6 * r.std(), 8 * np.median(np.abs(r))); a = SimpleNamespace(**{n: v[k] for n, v in vars(a).items()}); a.e *= np.sqrt(both()[1] / (len(a.y) - 13)); t, _, P = both(); return dict(gain2=float(np.sum(shared() ** 2) + cost - t), inner_P=P)


def after(job):
    """second() for the finished fits of a star."""
    from lsf_1d import LSF1D
    sid, what, g, bp, orb, _, donors = job; os.nice(10); fn = OUT / f"{sid}.json"; r = json.loads(fn.read_text())
    if "gain2" in r["real"] and "im_x" in r:
        return
    lib = LSF1D(); o = F.read(C.ROOT / f"data/faint/candidates/{sid}.parquet", g, bp); a = astrometry(EA / f"{sid}.parquet"); soft = C.inflate(g)
    if "im_x" not in r:
        s = F.Star(o, lib); r["im_x"] = min((C.fit(s, C.by_thiele_innes, r[n]["x"], C.STEP_FREE) for n in ("real", "linear", "full")), key=lambda z: abs(z["chi2"] - r["img"]))["x"].tolist()
    for n, part in (("real", PART), ("linear", 0.0), ("full", 1.0)):
        r[n] |= second(a, Centroid(o, lib, part), r[n], r["im_x"], r["img"], soft, orb["x"][5])
    if what == "missed":
        cen = Centroid(o, lib); sims = simulated(a, orb, np.array(r["im_x"]), cen, donors, np.random.default_rng(sid % 2**32))
        assert np.allclose(sims["inner_P"], r["inner_P"])
        for n in ("turned", "triple"):
            r[n] = [z | second(b, cen, z, r["im_x"], r["img"], soft, orb["x"][5]) for z, b in zip(r[n], sims[n])]
    fn.with_suffix(".tmp").write_text(json.dumps(r)); fn.with_suffix(".tmp").rename(fn)


def one(job):
    from lsf_1d import LSF1D
    sid, what, g, bp, orb, mass, donors = job; os.nice(10); fn = OUT / f"{sid}.json"
    if fn.exists() and json.loads(fn.read_text()).get("version") == VERSION:
        return
    t0 = time.time(); lib = LSF1D(); o = F.read(C.ROOT / f"data/faint/candidates/{sid}.parquet", g, bp); s = F.Star(o, lib); a = astrometry(EA / f"{sid}.parquet"); soft = C.inflate(g); rng = np.random.default_rng(sid % 2**32); starts = []
    for p in PERIODS if what == "missed" else (orb["x"][5], 9):
        q = F.orbit(s, np.random.default_rng([5, int(10 * p)]), n=30, periods=(p,))[1]; f = F.ratio(q[-1]); starts.append(np.r_[q[:7], f / (1 + f)])
    X = orb["x"]; e = np.clip(X[4], 0.02, 0.9); starts += [np.r_[np.log(X[5]), np.log(e / (C.EMAX - e)), X[6], k * C.thiele_innes(1, X[1] + np.pi, *X[2:4]), 0.45] for k in (20, 45)]
    im = min((C.fit(s, C.by_thiele_innes, x, C.STEP_FREE) for x in starts), key=lambda z: z["chi2"]); cen = Centroid(o, lib); run = lambda b, c=cen: test(s, b, c, orb, starts, im["chi2"], soft, mass); r = dict(version=VERSION, source_id=sid, set=what, g=g, dr4_P=float(X[5]), img=im["chi2"]) | aligned(a, im["x"])
    r["real"], r["linear"], r["full"] = run(a), run(a, Centroid(o, lib, 0.0)), run(a, Centroid(o, lib, 1.0))
    if what == "missed":
        sims = simulated(a, orb, im["x"], cen, donors, rng); r["inner_P"] = sims.pop("inner_P")
        for n, z in sims.items():
            r[n] = [run(b) for b in z]
    r["im_x"] = im["x"].tolist()
    r["seconds"] = time.time() - t0; fn.with_suffix(".tmp").write_text(json.dumps(r)); fn.with_suffix(".tmp").rename(fn)


def measure(job):
    """Slope and error of the observed further shift against the predicted one, on the orbit of the images alone; acceleration, jerk and the shift in proportion to the separation are free."""
    from lsf_1d import LSF1D
    sid, _, g, bp, *_ = job; os.nice(10); lib = LSF1D(); o = F.read(C.ROOT / f"data/faint/candidates/{sid}.parquet", g, bp); a = astrometry(EA / f"{sid}.parquet"); x = np.array(json.loads((C.D / f"orbits_flagged/{sid}.json").read_text())["free_x"]); w = C.by_thiele_innes(x, a)
    A = np.c_[five(a), w, a.S * a.t**2, a.C * a.t**2, a.S * a.t**3, a.C * a.t**3] / a.e[:, None]; y, z = proj(A, a.y / a.e)[0], proj(A, Centroid(o, lib).further(w, x[7]) / a.e)[0]; return z @ y / (z @ z), np.sqrt(y @ y / len(y) / (z @ z))


def centroid():
    with Pool(3) as p:
        v, e = np.array(p.map(measure, [j for j in jobs() if j[1] == "agree"])).T
    w = e**-2; print(f"part of the predicted further shift: {(v * w).sum() / w.sum():.3f} +- {w.sum() ** -0.5:.3f}, chi2 {np.sum(((v - (v * w).sum() / w.sum()) / e) ** 2):.0f} for {len(v) - 1}")


def both_steps(job):
    one(job); after(job)


def jobs():
    c = Table.read(C.D / "candidates.ecsv").to_pandas().set_index("source_id"); o = C.orbits(); red = c[(c.bp_rp > 1.7) & c.g.between(13, 17)].index; donors = np.array([o[i]["x"] for i in red if 0.1 < o[i]["x"][5] < 7])
    return [(int(x["source_id"]), str(x["set"]), float(x["g"]), float(x["bp_rp"]), o[int(x["source_id"])], float(c.assumed_mass_msun[int(x["source_id"])]), donors) for x in Table.read(LIST)]


def fetch():
    import dza
    for i in Table.read(LIST)["source_id"].tolist():
        if not (EA / f"{i}.parquet").exists():
            dza.fetch("EpochAstrometry", [i], str(EA), columns=["source_id", "transit_id", "ra0", "dec0", "obs_time_tcb", "centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al", "used_by_agis_al"])


def share(k, seed=0, draws=20000):
    """Share of pairs [%] among the red candidates of Sect. sec:planets: that of the orbit test plus k more, drawn from the unflagged stars. Counting errors of both, completeness and false alarms as in planet_candidates.share. Also with the largest possible overlap: per bin of
    size, as many of the k as the completeness correction has already added."""
    import pandas as pd
    import planet_candidates as P
    c, n, p = P.load(); sel = lambda x: x[(x["sample"] == "faint") & x.red & ~x.get("wd_candidate", pd.Series(False, x.index)).astype(bool)]; c, n, p = sel(c), sel(n), sel(p); A = c[(c.g < 17) & (c.expected > P.LEAST)]; rng = np.random.default_rng(seed)
    q = lambda a, b: rng.beta(a + 0.5, b - a + 0.5, draws); fa, pairs, added = q(n.hit.sum(), len(n)), np.zeros(draws), {}
    for b, x in A.groupby("bin", observed=True):
        y = p[p.bin == b]; y = y if len(y) >= 5 else p[p.bin == p.bin.cat.categories[-2]]; e = len(x) * (q(x.hit.sum(), len(x)) - fa) / (q(y.hit.sum(), len(y)) - fa); pairs += e; added[b] = float(np.median(e) * (1 - y.hit.mean()))
    u = A[~A.hit]; got = rng.binomial(len(u), q(len(k), len(u))) if isinstance(k, list) else k; w = u[u.source_id.isin(k)].groupby("bin", observed=False).size(); overlap = sum(min(w.get(b, 0), v) for b, v in added.items()); pc = lambda v: [round(float(z), 1) for z in np.percentile(100 * v / len(A), [50, 16, 84])]
    return dict(orbit_test=pc(pairs), with_companions=pc(pairs + got), largest_overlap=round(overlap, 1), with_largest_overlap=pc(pairs + got - overlap))


def table():
    """One row per star, and the numbers of the paper. A pair: an inner orbit gains less than PASS, and the total mass is within a factor of 3 (3.3 with the soft edge) of the assumed one."""
    import pandas as pd
    R = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]; ok = lambda z, lim=PASS: z["gain2"] < lim and 0.02 < z["h1_B"] < 0.98 and abs(np.log(z["mass_ratio"])) < np.log(3.3); m, k = ([r for r in R if r["set"] == x] for x in ("missed", "agree")); N = {}
    for lim in (PASS / 2, PASS, 2 * PASS):
        N[f"gain<{lim:g}"] = {n: [sum(ok(r[n], lim) for r in m), len(m)] for n in ("real", "linear", "full")} | dict(agree=[sum(ok(r["real"], lim) for r in k), len(k)]) | {n: [sum(ok(z, lim) for r in m for z in r[n]), sum(len(r[n]) for r in m)] for n in ("turned", "triple")}
    t = Table(rows=[dict(source_id=r["source_id"], set=r["set"], g=r["g"], dr4_P_yr=r["dr4_P"], one_orbit=bool(ok(r["real"])), corr=r["corr"], corr_rank=r["corr_rank"]) | {n: r["real"][n] for n in ("gain2", "inner_P", "excess", "nobs", "sep_P", "h1_P", "h1_e", "h1_a", "h1_beta", "h1_B", "mass_ratio")} | {f"gain2_{n}": r[n]["gain2"] for n in ("linear", "full")} | {f"one_orbit_{n}": bool(ok(r[n])) for n in ("linear", "full")} for r in R]); t.write(C.D / "companions.ecsv", overwrite=True)
    d = t.to_pandas(); g = d[(d.set == "missed") & d.one_orbit]; f, e = (N[f"gain<{PASS:g}"][x] for x in ("triple", "agree")); f, e = f[0] / f[1], e[0] / e[1]; every = d[(d.set == "missed") & d.one_orbit & d.one_orbit_linear & d.one_orbit_full]; q = lambda v: [round(float(x), 2) for x in np.quantile(v, [0.16, 0.5, 0.84])]
    N |= dict(pairs=len(g), all_three_models=len(every), corrected=round((len(g) - f * len(m)) / (e - f), 1), mass_ratio=q(g.mass_ratio), longer_than_dr4=int((g.h1_P > 1.1 * g.dr4_P_yr).sum()), longer_than_data=int((g.h1_P > 5.5).sum()), P=q(g.h1_P), aligned_best_fifth=[int((g.corr_rank < 0.2).sum()), len(g)], share=share(g.source_id.tolist()), share_all_three=share(every.source_id.tolist()))
    (C.D / "companion_numbers.json").write_text(json.dumps(N, indent=1, default=float)); print(json.dumps(N, default=float)); print(d[(d.set == "missed") & ~d.one_orbit][["source_id", "dr4_P_yr", "inner_P", "gain2", "gain2_linear", "gain2_full", "excess", "h1_P", "h1_B", "mass_ratio", "corr_rank"]].round(2).to_string())


def figure():
    """paper/figs/candidate_companions.pdf: gain of an inner orbit for known pairs, the missed companions and simulated triples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from planet_candidates import BLUE, CW, GREY, ORANGE  # sets the fonts
    R = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]; real = lambda k: [r["real"]["gain2"] for r in R if r["set"] == k]; rows = ((real("agree"), BLUE, "Known pairs"), (real("missed"), ORANGE, "Missed companions"), ([z["gain2"] for r in R if r["set"] == "missed" for z in r["triple"]], GREY, "Simulated triples"))
    edges = PASS * 10 ** np.arange(-1.05, 3.31, 0.15)  # the limit is an edge
    fig, ax = plt.subplots(3, 1, figsize=(CW, 3.0), sharex=True)
    for a, (v, c, lab) in zip(ax, rows):
        assert edges[0] < min(v) and max(v) < edges[-1]
        a.hist(v, edges, color=c, rwidth=0.88); a.axvline(PASS, color="k", lw=0.8, ls="--"); a.text(0.98, 0.9, f"{lab} ({len(v)})", transform=a.transAxes, ha="right", va="top"); a.spines[["top", "right"]].set_visible(False); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True)); a.set_ylim(0, a.get_ylim()[1] * 1.12)
    ax[0].text(PASS * 1.12, 0.62, "limit", transform=ax[0].get_xaxis_transform(), fontsize=7); ax[1].set_ylabel("Number"); ax[2].set(xscale="log", xlim=(edges[0], edges[-1]), xlabel=r"Decrease of $\chi^2$ with an additional inner orbit"); fig.tight_layout(h_pad=0.4); fig.savefig(C.ROOT / "paper/figs/candidate_companions.pdf"); plt.close(fig)


def run(n=None):
    OUT.mkdir(parents=True, exist_ok=True); J = jobs()[:n]; t0 = time.time(); print(len(J), flush=True)
    with Pool(3) as p:
        for k, _ in enumerate(p.imap_unordered(both_steps, J)):
            if k % 10 == 9:
                print(k + 1, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; dict(fetch=fetch, run=lambda: run(int(a[1]) if len(a) > 1 else None), centroid=centroid, table=lambda: table(), figure=figure)[a[0]]()
