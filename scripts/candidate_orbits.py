"""Relative orbits of the luminous pairs among the DR4 planet candidates.

    uv run scripts/candidate_orbits.py dr4                 # archive: DR4 orbits with covariances -> data/planet_candidates/dr4_orbits.ecsv
    uv run scripts/candidate_orbits.py run SET [-j 3] [--limit N]    # SET: flagged | injected -> data/planet_candidates/orbits_SET/, resumable
                                                           # SET: missed | singles | discrepant | sb2: orbit search without a start, for unflagged candidates with a strong free fit, single stars like that,
                                                           # flagged pairs that contradict DR4 and double-lined ones
    uv run scripts/candidate_orbits.py collect SET         # -> data/planet_candidates/orbits_SET.ecsv

Three fits per star, all on the windows: `fixed`: scale and light fraction on the DR4 orbit; `prior`: all elements, with those of DR4 and their covariance as a prior; `free`: all elements, started at DR4.
Star 2 is the one opposite to the photocentre: its share of the mass exceeds its share of the light, as for the fainter star of a main-sequence pair. Its light fraction beta passes smoothly through 0.5, where the flux ratio
of the fainter star would run into its limit. The image term is divided by inflate(G)^2, the factor by which formal errors are too small (from `injected`).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import fit_1d as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/planet_candidates"
DR4 = D / "dr4_orbits.ecsv"
VERSION = 1
EMAX = 0.95
CAMPBELL = ["semi_major_axis", "arg_periastron", "pos_ascending_node", "inclination", "eccentricity", "period", "t_periastron"]
ORDER = {"OrbitalAlternative": [12, 13, 14, 15, 9, 10, 11], "AstroSpectroSB1": [5, 6, 7, 8, 11, 12, 13], "Orbital": range(5, 12), "OrbitalPoorlyConstrained": range(5, 12)}  # in `correlations`, DR4 data model
UNIT = np.array([1, np.pi / 180, np.pi / 180, np.pi / 180, 1, 1 / 365.25, 1 / 365.25])  # -> mas, rad, yr
STEP = np.array([0.02, 0.05, 0.05, 0.05, 0.02, 0.02, 0.05, 0.02])  # ln a, omega, node, i, e, P [yr], T0 - 2017.5 [yr], beta
STEP_FREE = np.array([0.02, 0.1, 0.05, 2, 2, 2, 2, 0.02])  # as fit_1d.SCALE["orbit"], but beta instead of f


def inflate(g):
    """2 at G < 13 (another noise model) and 4 at G = 13-16 bring the pulls of the injected pairs to 1; at G = 19 formal errors of free positions are right."""
    return 2.0 if g < 13 else float(np.interp(g, [16, 19], [4.0, 1.0]))


def current(fn, g):
    d = json.loads(fn.read_text()) if fn.exists() else {}; return d.get("version") == VERSION and d.get("soft") == inflate(g)


def dr4():
    from faint_candidates import query
    c = ["source_id", "solution_type", "significance", "parallax", "parallax_error", "correlations", *CAMPBELL, *(f"{k}_error" for k in CAMPBELL)]
    query(f"SELECT {', '.join('n.' + k for k in c)} FROM gaiadr4.gaia_exoplanet_candidates AS c JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id = c.source_id").write(DR4, overwrite=True)


def orbits():
    """The most significant orbit per star, as in faint_orbit_test.orbits: photocentre elements [mas, rad, yr] and covariance."""
    t = Table.read(DR4); t = t[[s in ORDER and a is not np.ma.masked for s, a in zip(t["solution_type"], t["semi_major_axis"])]]
    t = t[np.argsort(-np.ma.filled(t["significance"].astype(float), 0), kind="stable")]; t = t[np.unique(t["source_id"], return_index=True)[1]]; o = {}
    for r in t:
        x = np.array([float(r[k]) for k in CAMPBELL]) * UNIT; e = np.array([0 if r[f"{k}_error"] is np.ma.masked else float(r[f"{k}_error"]) for k in CAMPBELL]) * UNIT
        v = np.array([float(k) for k in str(r["correlations"]).strip("()").split(",")]); n = round((1 + np.sqrt(1 + 8 * len(v))) / 2); C = np.zeros((n, n)); i, j = np.tril_indices(n, -1); C[i, j] = v; C = np.nan_to_num(C + C.T) + np.eye(n); k = list(ORDER[r["solution_type"]])
        w, V = np.linalg.eigh(C[np.ix_(k, k)] * np.outer(e, e) + np.diag((1e-4 * UNIT) ** 2))  # not positive definite for some; elements fixed in DR4 keep a tiny error
        o[int(r["source_id"])] = dict(x=x, cov=(V * np.clip(w, 1e-12, None)) @ V.T, plx=float(r["parallax"]), e_plx=float(r["parallax_error"]), kind=str(r["solution_type"]), significance=float(r["significance"]))
    return o


def thiele_innes(a, w, O, i):
    C, S, ci = np.cos, np.sin, np.cos(i)
    return a * np.array([C(w) * C(O) - S(w) * S(O) * ci, C(w) * S(O) + S(w) * C(O) * ci, -S(w) * C(O) - C(w) * S(O) * ci, -S(w) * S(O) + C(w) * C(O) * ci])


def track(P, e, tp, ti, S, C, t):
    x, y = F.kepler(P, np.clip(e, 0, EMAX), tp, t); return (ti[1] * x + ti[3] * y) * S + (ti[0] * x + ti[2] * y) * C


def by_elements(x, s):
    return track(max(x[5], 0.05), x[4], x[6], thiele_innes(np.exp(x[0]), *x[1:4]), s.wS, s.wC, s.wt)


def by_thiele_innes(x, s):
    return track(np.exp(x[0]), EMAX / (1 + np.exp(-x[1])), x[2], x[3:7], s.wS, s.wC, s.wt)


def fit(s, w, x, step, free=None, prior=None, soft=1.0, itmax=60):
    """Levenberg-Marquardt. Minimises chi2 / soft^2 + prior. Returns a dict: x, cov, chi2 of the images, penalty of the prior."""
    x, lam = np.array(x, float), 1e-3; free = np.arange(len(x)) if free is None else np.array(free); m, W = prior or (x, np.zeros((len(x), len(x))))

    def value(x):
        b = x[-1]; f = b / (1 - b); c, r, jw, jf = s.windows(w(x, s), f); J = []
        for i in free[free < len(x) - 1]:
            d = np.zeros(len(x)); d[i] = 0.01 * step[i]; J.append(jw * ((w(x + d, s) - w(x - d, s)) / (2 * d[i]))[:, None])
        J = np.array(J + [jf * (1 + f) ** 2]).reshape(len(free), -1); p = x - m
        return c / soft**2 + p @ W @ p, J @ J.T / soft**2 + W[np.ix_(free, free)], J @ r.ravel() / soft**2 + (W @ p)[free], c

    def clip(x):
        x[-1] = np.clip(x[-1], 0.02, 0.98)
        if w is by_elements:
            x[4] = np.clip(x[4], 0, EMAX)
        return x

    x = clip(x); c, H, g, im = value(x)
    for _ in range(itmax):
        d = -np.linalg.solve(H + np.diag(lam * np.diag(H) + 1e-12), g); d *= min(1, 1 / max(np.abs(d / (15 * step[free])).max(), 1e-9)); new = x.copy(); new[free] += d; new = clip(new); n = value(new)
        if n[0] < c:
            done = c - n[0] < 1e-3; x, (c, H, g, im), lam = new, n, lam / 5
            if done:
                break
        else:
            lam *= 8
            if lam > 1e8:
                break
    cov = np.linalg.pinv(H, hermitian=True); return dict(x=x, cov=cov, chi2=im, penalty=c - im / soft**2, total=c)


def best(fits):
    return min(fits, key=lambda r: r["total"])


def three(s, o, soft):
    """The three fits of a Star to the DR4 orbit o."""
    x = o["x"].copy(); x[1] += np.pi; W = np.zeros((8, 8)); W[1:7, 1:7] = np.linalg.inv(o["cov"][1:, 1:]); q = lambda a, b: np.r_[np.log(a), x[1:], b]
    fixed = best(fit(s, by_elements, q(a, b), STEP, free=[0, 7], soft=soft) for a in (10, 20, 35, 60) for b in (0.35, 0.65))
    starts = [np.r_[fixed["x"][:7], b] for b in (fixed["x"][7], 1 - fixed["x"][7])]; m = q(1.0, 0.5)
    prior = best(fit(s, by_elements, z, STEP, prior=(m, W), soft=soft) for z in starts); free = []
    for z in (fixed["x"], prior["x"]):
        e = np.clip(z[4], 0.02, 0.9); ti = thiele_innes(np.exp(z[0]), *z[1:4])
        for k, b in ((1, z[7]), (1, 0.5), (0.8, z[7]), (1.25, z[7])):
            free.append(fit(s, by_thiele_innes, np.r_[np.log(z[5] * k), np.log(e / (EMAX - e)), z[6], ti, b], STEP_FREE, soft=soft))
    return fixed, prior, best(free)


def parallax_factor(ra, dec, t, S, C):
    """Along-scan parallax factors at t [yr from 2017.5], within 0.002 of those of the archive."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    x, y, z = 1.01 * get_body_barycentric("earth", Time(F.TREF + t, format="jyear", scale="tcb")).xyz.to_value("au"); a, d = np.radians([ra, dec])  # Gaia is 0.01 au farther out
    return (x * np.sin(a) - y * np.cos(a)) * S + (x * np.cos(a) * np.sin(d) + y * np.sin(a) * np.sin(d) - z * np.cos(d)) * C


def centroids(s, w, f):
    """centroid_response.centroid for all windows of a Star at once: shift of a single star fitted to the noiseless blend."""
    from lsf_1d import look
    X = s.X - s.pk[:, None]; g = (np.abs(X) < 1e4).astype(float); m = (look(s.L, s.x, s.dx, X) + f * look(s.L, s.x, s.dx, X - w[:, None])) / (1 + f) * g; c = f / (1 + f) * w
    for _ in range(12):
        l, d = look(s.L, s.x, s.dx, X - c[:, None]) * g, look(s.D, s.x, s.dx, X - c[:, None]) * g; k = (l * m).sum(1) / (l * l).sum(1); r = m - k[:, None] * l; J = -k[:, None] * d; J = J - ((J * l).sum(1) / (l * l).sum(1))[:, None] * l; c = c + np.clip((J * r).sum(1) / (J * J).sum(1), -10, 10)
    return c


def masses(s, r, o):
    """Total mass [Msun] and mass ratio star 2 / star 1 from the fit with the DR4 prior and the photocentre orbit."""
    from centroid_response import orbit_response
    x, P = r["x"], r["cov"]; a, b = np.exp(x[0]), x[7]; w = by_elements(x, s); pf = parallax_factor(o["ra"], o["dec"], s.wt, s.wS, s.wC); beta = orbit_response(np.arctan2(s.wS, s.wC), s.wt, pf, w, centroids(s, w, b / (1 - b)))
    M = (a / o["plx"]) ** 3 / x[5] ** 2; J = np.zeros(8); J[0], J[5] = 3, -2 / x[5]; k = o["x"][0] / a; B = beta + k; Z = np.zeros(8); Z[0], Z[7] = -k, beta / b; eB = np.sqrt(Z @ P @ Z + o["cov"][0, 0] / a**2)
    return dict(mass=M, e_mass=M * np.sqrt(J @ P @ J + (3 * o["e_plx"] / o["plx"]) ** 2), beta_eff=beta, a_phot=o["x"][0], e_a_phot=np.sqrt(o["cov"][0, 0]), B=B, e_B=eB, q=B / (1 - B), e_q=eB / (1 - B) ** 2)


def shape(r, name):
    """Largest separation on the sky and elements of a fit, for the table."""
    from faint_orbit_test import sky_max
    x, c = r["x"], np.sqrt(np.clip(np.diag(r["cov"]), 0, None)); o = dict(chi2=r["chi2"])
    if name == "free":
        e = EMAX / (1 + np.exp(-x[1])); o |= {k: v for k, v in F.elements(np.r_[x[:7], 0]).items()} | dict(beta=x[7], e_beta=c[7], e_P_yr=np.exp(x[0]) * c[0], e_e=c[1] * e * (1 - e / EMAX), e_T0=c[2]); ti = x[3:7]
        J = np.array([(F.elements(np.r_[x[:3], x[3:7] + d, 0])["a"] - F.elements(np.r_[x[:3], x[3:7] - d, 0])["a"]) / 0.02 for d in 0.01 * np.eye(4)]); o["e_a"] = np.sqrt(J @ r["cov"][3:7, 3:7] @ J)
    else:
        a, ti = np.exp(x[0]), thiele_innes(np.exp(x[0]), *x[1:4]); O = np.degrees(x[2]) % 360; w = np.degrees(x[1]) + (180 if O >= 180 else 0); o |= dict(a=a, omega=w % 360, Omega=O % 180, i=np.degrees(x[3]), e=x[4], P_yr=x[5], T0=F.TREF + x[6], beta=x[7], e_a=a * c[0], e_beta=c[-1], corr_a_beta=float(r["cov"][0, -1] / max(c[0] * c[-1], 1e-30)))
        if name == "prior":
            o |= dict(penalty=r["penalty"], e_omega=np.degrees(c[1]), e_Omega=np.degrees(c[2]), e_i=np.degrees(c[3]), e_e=c[4], e_P_yr=c[5], e_T0=c[6], corr_a_P=float(r["cov"][0, 5] / max(c[0] * c[5], 1e-30)))
    return {f"{name}_{k}": float(v) for k, v in (o | dict(size=float(sky_max(min(o["e"], EMAX), *ti)))).items()}


PERIODS = (0.8, 1.1, 1.5, 2, 2.7, 3.5, 4.5, 6, 9)


def search(s, seed=0):
    """Best orbit from random starts at every period of a grid, and the best one more than 20 % away in period."""
    r = []
    for P in PERIODS:
        q = F.orbit(s, np.random.default_rng([seed, int(10 * P)]), periods=(P,))[1]; f = F.ratio(q[-1]); r.append(fit(s, by_thiele_innes, np.r_[q[:7], f / (1 + f)], STEP_FREE))
    b = best(r); far = [z for z in r if abs(z["x"][0] - b["x"][0]) > np.log(1.2)]; return b, best(far) if far else None


def blind(job):
    sid, path, g, c, faint, like, out = job; os.nice(10); fn = out / f"{sid}.json"
    if current(fn, g):
        return 0
    t0 = time.time(); s = star(path, g, c, faint); d = dict(version=VERSION, source_id=sid, orbit_of=like, g=g, bp_rp=c, nwin=s.nwin, ntransit=len(s.tid), dof=s.dof, chi2_single=s.single, soft=float(inflate(g)), span=float(np.ptp(s.wt)))
    if s.nwin >= 80:
        m = F.fit(s, ("static", "linear", "quad")); d |= {f"chi2_{k}": float(v[0]) for k, v in m.items()} | dict(linear_rho=float(np.hypot(*m["linear"][1][:2]))); b, other = search(s); d |= shape(b, "free") | dict(free_x=b["x"].tolist(), free_cov=b["cov"].tolist())
        if other:
            d |= dict(other_P_yr=float(np.exp(other["x"][0])), other_chi2=other["chi2"], other_a=F.elements(np.r_[other["x"][:7], 0])["a"])
    d["seconds"] = time.time() - t0; fn.with_suffix(".tmp").write_text(json.dumps(d)); fn.with_suffix(".tmp").rename(fn); return 1


GAIN, WIDE = 1.0, 2.0  # a strong free linear or quadratic fit; at most this factor wider than expected, or the companion is a third star


def missed():
    from faint_split import chosen
    t = Table.read(D / "candidates.ecsv"); b = Table.read(ROOT / "data/bright/orbit_candidates.ecsv"); free = {int(r["source_id"]): (r["free_gain"], r["free_rho"]) for r in b}
    for f in (ROOT / "data/faint/candidate_fits").glob("*.json"):
        d = json.loads(f.read_text())
        if "linear" in d:
            free[d["id"]] = tuple(chosen(d)[k] for k in ("gain", "rho"))
    return [(int(r["source_id"]), ROOT / ("data/faint/candidates" if r["g"] > 13 else "data/bright/images") / f"{r['source_id']}.parquet", float(r["g"]), float(r["bp_rp"]), bool(r["g"] > 13), int(r["source_id"]))
            for r in t if not r["luminous"] and int(r["source_id"]) in free and free[int(r["source_id"])][0] > GAIN and free[int(r["source_id"])][1] < WIDE * r["expected"]]


def singles(seed=12):
    """Single stars with as strong a free fit, each with the distance and DR4 orbit of an unflagged candidate of similar colour and magnitude."""
    import bright_candidates as B
    import pandas as pd
    from faint_split import nulls
    t = Table.read(D / "candidates.ecsv"); t = t[~t["luminous"]]; rng = np.random.default_rng(seed); n = nulls(); red = set(Table.read(ROOT / "selections/faint_red.ecsv")["source_id"].tolist()); n = n[~n.confirmed & n.id.isin(red)]
    b = Table.read(ROOT / "data/bright/orbit_nulls.ecsv").to_pandas(); path = {x[0]: x[1] for x in B.nulls()}; x = pd.concat([pd.DataFrame(dict(id=n.id, g=n.g, c=n.c, gain=n.gain, rho=n.rho)), pd.DataFrame(dict(id=b.source_id, g=b.g, c=b.bp_rp, gain=b.free_gain, rho=b.free_rho))]); jobs = []
    for r in x[x.gain > GAIN].itertuples():
        q = np.flatnonzero((t["g"] > 13) == (r.g > 13)); k = t[int(rng.choice(q[np.argsort(np.hypot(np.asarray(t["bp_rp"])[q] - r.c, np.asarray(t["g"])[q] - r.g))[:60]]))]
        if r.rho < WIDE * k["expected"]:
            jobs.append((int(r.id), path.get(r.id, ROOT / f"data/faint/red/{r.id}.parquet"), float(r.g), float(r.c), bool(r.g > 13), int(k["source_id"])))
    return jobs


LIMIT = 16.8  # of the prior's penalty: 1 % for 6 degrees of freedom; 3 % of the injected pairs exceed it


def again(verdict=None):
    """Flagged pairs whose images contradict the DR4 orbit, or those with a spectroscopic verdict."""
    t = Table.read(D / "orbits_flagged.ecsv"); s = Table.read(ROOT / "selections/spectroscopy.ecsv"); s = set(s["source_id"][s["verdict"] == verdict].tolist()); keep = set(t["source_id"][t["prior_penalty"] > LIMIT].tolist()) if verdict is None else s
    return [(*x[:5], x[0]) for x in flagged(orbits()) if x[0] in keep]


def star(path, g, c, faint, pair=None):
    import bright_candidates as B
    from lsf_1d import LSF1D
    o = F.read(path, g, c) if faint else B.windows(path, g, c); lib = LSF1D() if faint else B.LSF2D(g)
    if pair:
        from faint_orbit_test import inject
        o = inject(o, *pair) if faint else B.inject(o, *pair, lib)
    return F.Star(o, lib)


def one(job):
    sid, path, g, c, faint, orb, draw, out = job; os.nice(10); fn = out / f"{sid}.json"
    if current(fn, g):
        return 0
    d, t0, pair = dict(version=VERSION, source_id=sid, g=g, bp_rp=c), time.time(), None
    if draw:  # the DR4 orbit is off the true one by its errors
        t = draw["x"]; r = dict(period=t[5] * 365.25, eccentricity=t[4], t_periastron=t[6] * 365.25) | dict(zip(("tia", "tib", "tif", "tig"), thiele_innes(1, t[1] + np.pi, t[2], t[3])))
        pair = (r, draw["size"], draw["f"]); d |= dict(orbit_of=draw["orbit_of"], true_size=draw["size"], true_f=draw["f"], true_P=t[5], true_e=t[4], true_T0=F.TREF + t[6], true_a=draw["a"])
    s = star(path, g, c, faint, pair); d |= dict(nwin=s.nwin, ntransit=len(s.tid), dof=s.dof, chi2_single=s.single, soft=float(inflate(g)), dr4_P_yr=orb["x"][5], dr4_e=orb["x"][4], span=float(np.ptp(s.wt)))
    if s.nwin >= 80:
        for name, r in zip(("fixed", "prior", "free"), three(s, orb, inflate(g))):
            d |= shape(r, name); d[f"{name}_x"], d[f"{name}_cov"] = r["x"].tolist(), r["cov"].tolist()
            if name == "prior" and not draw:
                d |= {k: float(v) for k, v in masses(s, r, orb).items()} | dict(parallax=orb["plx"], e_parallax=orb["e_plx"], solution_type=orb["kind"], significance=orb["significance"])
        d["seconds"] = time.time() - t0
    fn.with_suffix(".tmp").write_text(json.dumps(d)); fn.with_suffix(".tmp").rename(fn); return 1


def flagged(o):
    t = Table.read(D / "candidates.ecsv"); t = t[t["luminous"]]
    return [(int(r["source_id"]), ROOT / ("data/faint/candidates" if r["g"] > 13 else "data/bright/images") / f"{r['source_id']}.parquet", float(r["g"]), float(r["bp_rp"]), bool(r["g"] > 13), o[int(r["source_id"])] | dict(ra=float(r["ra"]), dec=float(r["dec"])), None) for r in t]


def injected(o, seed=11):
    """Companions on orbits of flagged candidates of similar colour, in the images of single stars. Sizes and errors of the DR4 orbits are those of the flagged pairs."""
    import bright_candidates as B
    from faint_orbit_test import sky_max
    t = Table.read(D / "candidates.ecsv"); t = t[t["luminous"]]; rng = np.random.default_rng(seed); n = Table.read(ROOT / "selections/faint_red.ecsv"); n = n[n["role"] == "null"]; jobs = []
    stars = [(int(r["source_id"]), ROOT / f"data/faint/red/{r['source_id']}.parquet", float(r["g"]), float(r["bp_rp"])) for r in n] + B.nulls()
    for sid, p, g, c in stars:
        q = np.flatnonzero((t["g"] > 13) == (g > 13)); r = t[int(rng.choice(q[np.argsort(np.abs(np.asarray(t["bp_rp"])[q] - c))[:60]]))]; d = o[int(r["source_id"])]
        for _ in range(100):
            x = rng.multivariate_normal(d["x"], d["cov"])
            if 0 <= x[4] < 0.95 and x[5] > 0.1:
                break
        else:
            x = d["x"]
        size, f = float(r["size"]) * np.exp(rng.normal(0, 0.1)), float(rng.uniform(0.4, 1)); a = size / sky_max(x[4], *thiele_innes(1, *x[1:4])); jobs.append((sid, p, g, c, bool(g > 13), d, dict(x=x, size=size, f=f, a=float(a), orbit_of=int(r["source_id"]))))
    return [jobs[i] for i in rng.permutation(len(jobs)) if jobs[i][1].exists()]


SETS = dict(flagged=flagged, injected=injected)
BLIND = dict(missed=missed, singles=singles, discrepant=again, sb2=lambda: again("SB2"))


def run(what, j, limit):
    out = D / f"orbits_{what}"; out.mkdir(parents=True, exist_ok=True); jobs = [(*x, out) for x in (BLIND[what]() if what in BLIND else SETS[what](orbits()))][:limit]; t0 = time.time(); print(len(jobs), what, flush=True)
    with Pool(j) as p:
        for k, _ in enumerate(p.imap_unordered(blind if what in BLIND else one, jobs, chunksize=1)):
            if k % 50 == 49:
                print(k + 1, f"{time.time() - t0:.0f} s", flush=True)
    collect(what)


def collect(what):
    o = [{k: v for k, v in json.loads(f.read_text()).items() if not isinstance(v, list)} for f in sorted((D / f"orbits_{what}").glob("*.json"))]; c = list(dict.fromkeys(k for x in o for k in x))
    Table({k: [x.get(k, np.nan) for x in o] for k in c}).write(D / f"orbits_{what}.ecsv", overwrite=True); print(len(o), "stars")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["dr4", "run", "collect"]); ap.add_argument("set", nargs="?"); ap.add_argument("-j", type=int, default=3); ap.add_argument("--limit", type=int); a = ap.parse_args()
    {"dr4": dr4, "run": lambda: run(a.set, a.j, a.limit), "collect": lambda: collect(a.set)}[a.what]()
