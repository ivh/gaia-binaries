"""Empirical Gaia AF line-spread functions from epoch_image windows, and a two-component fit.

Library used by joint_fit.py and the other fitting scripts. All positions are along-scan local-plane coordinates [mas].
"""

import os
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.optimize import least_squares

from lsf_v2_release import ac_position, exposure
from window_quality import E_SAT, expected, flagged

XMAX = 600.0
GRID_MAX = 650.0
CACHE_VERSION = "v6-wings"
WING_START = 440.0
WING_WINDOWS = 40

# model-error terms (sigma^2 = p + (A*p)^2 + (B*F)^2), recalibrated from template residuals
INITIAL_NOISE = (0.05, 5e-4)
A_REL, B_WIN = INITIAL_NOISE


def arr(cell):
    if isinstance(cell, (list, tuple, np.ndarray)):  # parquet (DZA mirror) gives real (nested) lists
        flat = []
        stack = [cell]
        while stack:  # flatten in order (af19_samples is a list per CCD)
            c = stack.pop()
            if isinstance(c, (list, tuple, np.ndarray)):
                stack.extend(reversed(list(c)))
            else:
                flat.append(np.nan if c is None else float(c))
        return np.array(flat)
    s = str(cell).strip("()")
    if not s or s == "--":
        return np.array([])
    return np.array([float(x) if x.strip() not in ("", "null", "NaN") else np.nan for x in s.split(",")])


def transit_rev(tid):
    """OBMT revolution of a transit."""
    return 204800 * ((int(tid) >> 17) & 0x000003FFFFFFFFFF) / 21600e9


def transit_year(tid):
    # anchored at OBMT 1078.3795 rev = 2014-07-25 10:30, 4 rev/day
    return 2010.0 + (1666.4375 + (transit_rev(tid) - 1078.3795) / 4) / 365.25


# Transits before the first decontamination (2014-09-23, OBMT ~1317; includes the EPSL) are dropped: the LSF was
# broader then (core 1-2 % of window flux below the library, growing with time), single stars fit 5-15x worse than
# later, and a broad single star mimics a near-equal close pair. No science data between rev 1315 and 1389.
REV_MIN = 1317.0


_COLOURS = None
COLOUR_CACHE = Path(__file__).resolve().parent.parent / "data" / "colours.ecsv"


def _save_colours():
    # merge with what other workers may have written meanwhile, then replace atomically
    have = dict(_COLOURS)
    if COLOUR_CACHE.exists():
        c = Table.read(COLOUR_CACHE)
        for a, b in zip(c["source_id"], c["bp_rp"]):
            have.setdefault(int(a), float(b))
    tmp = COLOUR_CACHE.with_suffix(f".{os.getpid()}.tmp.ecsv")
    Table(dict(source_id=list(have), bp_rp=list(have.values()))).write(tmp, overwrite=True)
    os.replace(tmp, COLOUR_CACHE)


def colour_of(source_id):
    """BP-RP from a local cache, filled from gaia_source via TAP (ESA, else the ARI mirror) on first need."""
    global _COLOURS
    if _COLOURS is None:
        _COLOURS = {}
        if COLOUR_CACHE.exists():
            c = Table.read(COLOUR_CACHE)
            _COLOURS = {int(a): float(b) for a, b in zip(c["source_id"], c["bp_rp"])}
    sid = int(source_id)
    if sid not in _COLOURS:
        if os.environ.get("GAIA_OFFLINE") == "1":
            raise RuntimeError(f"no cached colour for {sid} in {COLOUR_CACHE}")
        import pyvo
        q = f"SELECT source_id, bp_rp FROM gaiadr4.gaia_source WHERE source_id = {sid}"
        val = None
        for attempt in range(6):
            for url in ("https://gea.esac.esa.int/tap-server/tap", "https://gaia.ari.uni-heidelberg.de/tap"):
                try:
                    r = pyvo.dal.TAPService(url).run_sync(q).to_table()
                    val = float(np.ma.filled(r["bp_rp"].astype(float), np.nan)[0]) if len(r) else np.nan
                    break
                except Exception:  # noqa: BLE001 — both archives are overloaded at times
                    continue
            if val is not None:
                break
            time.sleep(10 * (attempt + 1))
        if val is None:
            raise RuntimeError(f"no colour for {sid}: both TAP services failed")
        _COLOURS[sid] = val
        _save_colours()
    return _COLOURS[sid]


def read_windows(fn, *, ac_trim=0, g=None, rejected=None):
    """AF2..AF9 profiles. Supply catalogue G for clean 2-D fits. Without G reproduce the calibration input."""
    if g is not None and not np.isfinite(g):
        raise ValueError("the saturation cut needs finite G")
    if str(fn).endswith(".parquet"):
        import pyarrow.parquet as pq
        t = pq.read_table(fn).to_pylist()
    else:
        t = Table.read(fn, format="ascii.csv")
    out = []
    col = colour_of(t[0]["source_id"]) if len(t) else np.nan
    for r in t:
        if r["g_class"] > 1:
            continue
        nal, nac = arr(r["n_samp_al"]).astype(int), arr(r["n_samp_ac"]).astype(int)
        a0, da = arr(r["sample_pos_al"]), arr(r["sample_size_al"])
        th = arr(r["scan_pos_angle"]); gates = arr(r["gates"])
        flat = arr(r["af19_samples"])
        tid = int(r["transit_id"]); fov = 1 + ((tid >> 15) & 3)
        if transit_rev(tid) < REV_MIN:
            continue
        k = 0
        for i in range(1, 10):
            n = nal[i] * nac[i]
            if n == 0:
                continue
            w = flat[k:k + n].reshape(nal[i], nac[i]); k += n
            if i == 1 or not np.isfinite(a0[i]):
                continue
            if g is not None:
                reason = None
                if w.shape != (18, 12):
                    reason = "shape"
                elif not np.isfinite(gates[i]) or flagged(gates[i]):
                    reason = "gate"
                else:
                    charge = expected(g, gates[i])
                    if not np.isfinite(charge):
                        reason = "gate"
                    elif charge > E_SAT:
                        reason = "sat"
                if reason:
                    if rejected is not None:
                        rejected[reason] += 1
                    continue
            elif gates[i] >= 64:
                continue
            p = np.nansum(w, axis=1)
            j = int(np.nanargmax(p))
            if j < 2 or j > len(p) - 3 or np.nanmax(p) <= 1:
                continue  # peak at window edge: truncated or confused, or no signal at all
            if ac_trim:
                if w.shape != (18, 12) or not 0 < ac_trim < 6:
                    raise ValueError(f"cannot trim {ac_trim} AC columns per edge from {w.shape}")
                full = p
                p = np.nansum(w[:, ac_trim:-ac_trim], axis=1)
                if p.sum() <= 0 or not np.isfinite(p).all():
                    continue
            out.append(dict(src=int(r["source_id"]), bp_rp=col, tid=tid, year=transit_year(tid), theta=th[i] % 360,
                            fov=fov, row=int(r["ccd_row"]), strip=i, gate=int(gates[i]),
                            x=a0[i] + da[i] * np.arange(len(p)), p=p))
            if ac_trim:
                out[-1]["full"] = full
    # expected charge [1e6 e-], for the v2 LSF: the measured flux of a window also rises with its sharpness
    if out:
        t = np.array([exposure(w["gate"]) for w in out])
        rate = np.median([np.nansum(w.get("full", w["p"])) for w in out] / t)
        for w, q in zip(out, rate * t / 1e6):
            w["Q"] = q
    return out


def peak(x, p):
    j = int(np.nanargmax(p)); d = x[1] - x[0]
    if j < 1 or j > len(p) - 2:
        return x[j]
    y0, y1, y2 = np.log(np.clip(p[j - 1:j + 2], 1, None))
    return x[j] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * d


def knots():
    half = np.r_[np.arange(20, 261, 20.0), 320, 380, 440, 500]
    return np.r_[[-XMAX] * 4, -half[::-1], 0, half, [XMAX] * 4]


def fit_spline(x, y, w, *, prior=None):
    """Weighted cubic fit. The global LSF must stand on its own. Shrink the
    wings of local bases to it, and those of additive corrections to zero."""
    good = np.isfinite(y) & np.isfinite(w) & (w > 0) & (np.abs(x) < XMAX)
    x, y, w = x[good], y[good], w[good]
    if prior is not None:
        # Integrate the penalty at the sample density of WING_WINDOWS windows.
        step = 5.0
        u = np.arange(WING_START + step / 2, XMAX, step)
        u = np.r_[-u[::-1], u]
        wing = np.abs(x) >= WING_START
        if not wing.any():
            raise ValueError("no outer samples to estimate the wing weights")
        weight = np.median(w[wing]) * np.sqrt(WING_WINDOWS * step / 58.9)
        x = np.r_[x, u]
        y = np.r_[y, prior(u)]
        w = np.r_[w, np.full_like(u, weight)]
    t = knots()
    # A missing outer basis can leave a huge finite coefficient even when
    # scipy's QR solver succeeds. Use the small Gram matrix only for this check.
    design = BSpline.design_matrix(x, t, 3).multiply(w[:, None]).tocsr()
    ev = np.linalg.eigvalsh((design.T @ design).toarray())
    if ev[0] <= 1e-8 * ev[-1]:
        raise ValueError("rank-deficient or ill-conditioned LSF fit")
    o = np.argsort(x)
    spl = make_lsq_spline(x[o], y[o], t, k=3, w=w[o])
    if not np.all(np.isfinite(spl.c)):
        raise ValueError("nonfinite LSF coefficients")
    return spl


class LSF:
    """Cubic B-spline LSF, normalised so that sum over a 58.9-mas sampled window ~ 1."""

    def __init__(self, spl):
        self.spl = spl

    def __call__(self, x):
        x = np.asarray(x, float)
        # Roll off in the unused grid margin, avoiding a step in the
        # interpolated profile and a spike in the position derivative.
        z = np.clip((np.abs(x) - XMAX) / (GRID_MAX - XMAX), 0, 1)
        return self.spl(np.clip(x, -XMAX, XMAX)) * (1 - z)**2 * (1 + 2*z)


def build_lsf(wins, niter=4, *, prior=None):
    """Iterate: per-window (x0, F) given LSF  <->  LSF given all (x - x0, p/F)."""
    x0 = np.array([peak(w["x"], w["p"]) for w in wins])
    F = np.array([np.nansum(w["p"]) for w in wins])
    lsf = None
    for it in range(niter):
        X = np.concatenate([w["x"] - c for w, c in zip(wins, x0)])
        Y = np.concatenate([w["p"] / f for w, f in zip(wins, F)])
        W = np.concatenate([f / sig(w["p"], f) for w, f in zip(wins, F)])
        spl = fit_spline(X, Y, W, prior=prior)
        # pin the origin: core centroid at 0
        g = np.linspace(-150, 150, 301); v = spl(g)
        shift = np.sum(g * v) / np.sum(v)
        lsf = LSF(fit_spline(X - shift, Y, W, prior=prior))
        for n, w in enumerate(wins):
            r = least_squares(lambda q: (q[1] * lsf(w["x"] - q[0]) - w["p"]) / sig(w["p"], F[n]),
                              [x0[n], F[n]], x_scale=[10, F[n]])
            x0[n], F[n] = r.x
    return lsf, x0, F


def sig(p, F):
    return np.sqrt(np.clip(p, 1, None) + (A_REL * p) ** 2 + (B_WIN * F) ** 2 + 25.0)


def key(w):
    return (w["fov"], w["row"], w["strip"])


def build_lsf_set(wins, min_n=40):
    """LSF per (fov, row, strip); fall back to per-strip, then global, if too few windows."""
    out = {}
    by = {}
    for w in wins:
        by.setdefault(key(w), []).append(w)
    glob = build_lsf(wins)[0]
    strip = {}
    for s in range(2, 10):
        ws = [w for w in wins if w["strip"] == s]
        try:
            strip[s] = build_lsf(ws, prior=glob)[0] if len(ws) >= min_n else glob
        except ValueError:
            strip[s] = glob
    for k, ws in by.items():
        try:
            out[k] = build_lsf(ws, prior=glob)[0] if len(ws) >= min_n else strip[k[2]]
        except ValueError:
            out[k] = strip[k[2]]
    return out, strip, glob


def gate_group(g):
    # gate id sets how many TDI lines integrate; the LSF core width depends strongly on it
    if g <= 5 and g != 0:
        return "4"
    if g in (6, 7):
        return "7"
    return str(g)  # 0 (ungated), 8, 9, 10, 11, 12, ...


YEAR_EDGES = [2016.0, 2017.3, 2018.6]
# Per-CCD (FoV x strip) time corrections: lower the template residuals but neither help nor hurt out of sample
# (the worse null tail seen first came from the Powell optimiser), so they are off by default.
TIME_PER_CCD = os.environ.get("LSF_TIME_PER_CCD", "0") == "1"


def year_bin(y):
    return int(np.digitize(y, YEAR_EDGES))


class Composite:
    def __init__(self, base, deltas):
        self.base, self.deltas = base, [d for d in deltas if d is not None]

    def __call__(self, x):
        v = self.base(x)
        for d in self.deltas:
            v = v + d(x)
        return v


class Scaled:
    def __init__(self, f, s):
        self.f, self.s = f, s

    def __call__(self, x):
        return self.s * self.f(x)


def colour_term(corr, w):
    d = corr.get(("colour", "D"))
    if d is None or not np.isfinite(w.get("bp_rp", np.nan)):
        return None
    # linear in colour, clipped to slightly beyond the template range to limit extrapolation
    lo, hi = corr[("colour", "range")]
    c = np.clip(w["bp_rp"], lo - 0.2, hi + 0.2)
    return Scaled(d, c - corr[("colour", "c0")])


def get_lsf(lsfs, w, corrections=True):
    if hasattr(lsfs, "profile"):
        if not corrections:
            raise ValueError("the released FITS reader requires corrections")
        # negative = reconstructed on ground (bit 7): gate_group below counts these as gate 4, and so do all published fits
        a = (*key(w), 4 if w["gate"] < 0 else w["gate"], w["year"])
        c = w.get("bp_rp", np.nan)
        return lsfs.function(*a, w["Q"], c, ac_position(w["tid"])) if hasattr(lsfs, "steps") else lsfs.function(*a, c)  # v2, v1
    d, strip, glob = lsfs[:3]
    base = d.get(key(w)) or strip.get(w["strip"]) or glob
    if not corrections or len(lsfs) < 4:
        return base
    corr = lsfs[3]
    return Composite(base, [corr.get(("gate", gate_group(w["gate"]))), corr.get(("year", year_bin(w["year"]))),
                            corr.get(("yearccd", (year_bin(w["year"]), w["fov"], w["strip"]))) if TIME_PER_CCD else None,
                            colour_term(corr, w)])


def build_corrections(wins, lsfs, niter=2, min_n=100):
    """Additive LSF corrections per gate group, per time bin, and linear in BP-RP (backfitting on
    template residuals)."""
    corr = {}
    cols = np.array([w.get("bp_rp", np.nan) for w in wins])
    c0 = float(np.nanmedian(cols))
    corr[("colour", "c0")] = c0
    corr[("colour", "range")] = (float(np.nanmin(cols)), float(np.nanmax(cols)))

    def residuals(lab):
        groups = {}
        for w in wins:
            l = get_lsf((*lsfs[:3], corr), w)
            r = least_squares(lambda q: (q[1] * l(w["x"] - q[0]) - w["p"]) / sig(w["p"], np.nansum(w["p"])),
                              [peak(w["x"], w["p"]), np.nansum(w["p"])])
            x0, F = r.x
            groups.setdefault(lab(w), []).append((w, w["x"] - x0, (w["p"] - F * l(w["x"] - x0)) / F, F / sig(w["p"], F)))
        return groups

    def spline(X, Y, W):
        return LSF(fit_spline(X, Y, W, prior=np.zeros_like))

    for _ in range(niter):
        # time correction also per (FoV, strip): CTI grows differently on each CCD, and for a given field the
        # scanning law ties time to scan angle, so a CCD-specific time error could mimic a pair
        kinds = [("gate", lambda w: gate_group(w["gate"])), ("year", lambda w: year_bin(w["year"]))]
        if TIME_PER_CCD:
            kinds.append(("yearccd", lambda w: (year_bin(w["year"]), w["fov"], w["strip"])))
        for kind, lab in kinds:
            for k in [kk for kk in corr if kk[0] == kind]:
                del corr[k]
            for gk, items in residuals(lab).items():
                if len(items) < min_n:
                    continue
                try:
                    corr[(kind, gk)] = spline(*(np.concatenate([i[j] for i in items]) for j in (1, 2, 3)))
                except ValueError:
                    pass
        # colour: residual = (c - c0) D(x)  ->  fit D to res/(c - c0) with weights |c - c0| w
        corr.pop(("colour", "D"), None)
        items = [i for i in residuals(lambda w: 0).get(0, []) if np.isfinite(i[0]["bp_rp"]) and abs(i[0]["bp_rp"] - c0) > 0.05]
        if len(items) >= min_n:
            dc = [np.full(len(i[1]), i[0]["bp_rp"] - c0) for i in items]
            X = np.concatenate([i[1] for i in items]); dc = np.concatenate(dc)
            Y = np.concatenate([i[2] for i in items]) / dc
            W = np.concatenate([i[3] for i in items]) * np.abs(dc)
            try:
                corr[("colour", "D")] = spline(X, Y, W)
            except ValueError:
                pass
    return corr


def fit_transit(ws, lsfs, f, wgrid=np.arange(-250, 251, 5.0)):
    """Two-component fit to all AF windows of one transit; returns w, sigma_w, chi2, chi2_single."""
    L = [get_lsf(lsfs, w) for w in ws]
    Fw = [np.nansum(w["p"]) for w in ws]

    def resid(q):
        wsep = q[0]; out = []
        for n, (w, l) in enumerate(zip(ws, L)):
            x0, F = q[1 + 2 * n], q[2 + 2 * n]
            m = F * (l(w["x"] - x0) + f * l(w["x"] - x0 - wsep)) / (1 + f)
            out.append((m - w["p"]) / sig(w["p"], Fw[n]))
        return np.concatenate(out)

    q0 = [0.0]
    for w in ws:
        q0 += [peak(w["x"], w["p"]), np.nansum(w["p"])]
    q0 = np.array(q0)
    # coarse grid in w (the light centre moves by f/(1+f) w, so shift x0 to stay near the peak)
    best = None
    for wv in wgrid:
        q = q0.copy(); q[0] = wv
        q[1::2] = q0[1::2] - wv * f / (1 + f)
        c = np.sum(resid(q) ** 2)
        if best is None or c < best[0]:
            best = (c, q)
    xs = np.r_[10.0, np.ravel([[10.0, q0[2 + 2 * n]] for n in range(len(ws))])]
    r = least_squares(resid, best[1], x_scale=xs)
    chi2 = np.sum(r.fun ** 2); dof = max(len(r.fun) - len(r.x), 1)
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * chi2 / dof
        sw = np.sqrt(cov[0, 0])
    except np.linalg.LinAlgError:
        sw = np.nan
    q1 = r.x.copy(); q1[0] = 0.0
    r1 = least_squares(lambda q: resid(np.r_[0.0, q]), q1[1:], x_scale=xs[1:])
    return r.x[0], sw, chi2, np.sum(r1.fun ** 2), dof


def group_transits(wins):
    g = {}
    for w in wins:
        g.setdefault(w["tid"], []).append(w)
    return g


def template_files(d):
    """DataLink csv or DZA parquet files of a template directory."""
    return sorted(list(Path(d).glob("*.csv")) + list(Path(d).glob("*.parquet")))


def load_dir(d):
    wins = []
    for fn in template_files(d):
        wins += read_windows(fn)
    return wins


def calibrate_noise(wins, lsfs):
    """Set A_REL, B_WIN from template residuals: var(resid) = p + (A p)^2 + (B F)^2."""
    global A_REL, B_WIN
    R, P, Fs = [], [], []
    for w in wins:
        l = get_lsf(lsfs, w)
        r = least_squares(lambda q: q[1] * l(w["x"] - q[0]) - w["p"], [peak(w["x"], w["p"]), np.nansum(w["p"])])
        R.append(r.fun); P.append(w["p"]); Fs.append(np.full(len(w["p"]), r.x[1]))
    R, P, Fs = map(np.concatenate, (R, P, Fs))
    bins = [0, 0.005, 0.02, 0.05, 0.15, 0.3, 0.7]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (P / Fs >= lo) & (P / Fs < hi)
        rows.append((np.median(P[s] / Fs[s]), np.mean((R[s] / Fs[s]) ** 2) - np.median(P[s] / Fs[s] ** 2)))
    rows = np.array(rows)
    c = np.linalg.lstsq(np.c_[rows[:, 0] ** 2, np.ones(len(rows))], np.clip(rows[:, 1], 0, None), rcond=None)[0]
    A_REL, B_WIN = float(np.sqrt(max(c[0], 1e-6))), float(np.sqrt(max(c[1], 1e-10)))
    return A_REL, B_WIN


V2_DIR = str(Path(__file__).resolve().parent.parent / "lsf" / "v2")


def lsf_version(directory=None):
    """Name of the LSF that new fits use."""
    f = Path(os.environ.get("GAIA_RELEASE_LSF", V2_DIR) if directory is None else directory) / "gaia_dr4_empirical_lsf_v2_faint.fits"
    if not f.exists():
        return "v1"
    from lsf_v2_release import LSF2
    return " ".join(LSF2(f).meta[k] for k in ("VERSION", "VARIANT", "CODE"))


def fit_version():
    """Keep the original and clean-window fits out of each other's resume queues."""
    version = lsf_version()
    return version if version == "v1" else version + " clean2d-1"


def match_fits(fits, lsf=None):
    """For tools that evaluate existing fits: select their LSF (file LSF in the folder, written by full_run.py; without it v1), unless GAIA_RELEASE_LSF is set."""
    mark = Path(fits) / "LSF"
    v2 = mark.exists() and mark.read_text().startswith("v2")
    base = Path(lsf) if lsf else Path(V2_DIR).parent
    os.environ.setdefault("GAIA_RELEASE_LSF", str(base / "v2" if v2 else base))


def cached_lsfs(tdir):
    """LSF and noise model for a template directory. For the two standard directories this is v2, from lsf/v2. GAIA_RELEASE_LSF overrides the folder: lsf for v1,
    empty for v1 from the templates themselves, as for any other directory (cached next to it, a rebuild takes minutes)."""
    import pickle
    global A_REL, B_WIN
    tdir = Path(tdir)
    directory = os.environ.get("GAIA_RELEASE_LSF", V2_DIR if tdir.name in ("templates_all", "templates_faint_all") and not TIME_PER_CCD else "")
    if directory:
        from lsf_release import LSFLibrary
        name = {"templates_all": "bright", "templates_faint_all": "faint"}[tdir.name]
        if (v2 := Path(directory) / f"gaia_dr4_empirical_lsf_v2_{name}.fits").exists():
            from lsf_v2_release import LSF2
            lib = LSF2(v2)
            A_REL, B_WIN = lib.A, lib.B
            return lib
        lib = LSFLibrary(Path(directory) / f"gaia_dr4_empirical_lsf_{name}.fits")
        if (lib.meta["REV_MIN"] != REV_MIN or lib.sigma0 != 5 or lib.meta["LIBRARY"] != name
                or lib.meta.get("STAMP", "").split()[:1] != [CACHE_VERSION]):
            raise ValueError(f"incompatible {name} library")
        A_REL, B_WIN = lib.A, lib.B
        return lib
    cache = tdir.with_name(tdir.name + ("_lsf_v5.pkl" if TIME_PER_CCD else "_lsf.pkl"))
    files = template_files(tdir)
    stamp = (len(files), max(f.stat().st_mtime for f in files), CACHE_VERSION + ("-yearccd" if TIME_PER_CCD else ""), f"revmin{REV_MIN:g}")
    if cache.exists():
        d = pickle.loads(cache.read_bytes())
        if d["stamp"] == stamp:
            A_REL, B_WIN = d["noise"]
            return d["lsfs"]
    A_REL, B_WIN = INITIAL_NOISE  # independent of previously loaded libraries
    wins = [w for f in files for w in read_windows(f)]
    lsfs = build_lsf_set(wins)
    calibrate_noise(wins, lsfs)  # first pass, needed as weights for the corrections
    lsfs = (*lsfs, build_corrections(wins, lsfs))
    calibrate_noise(wins, lsfs)
    cache.write_bytes(pickle.dumps(dict(stamp=stamp, lsfs=lsfs, noise=(A_REL, B_WIN))))
    return lsfs
