"""Experimental LSF with charge, time and red-star terms, on top of the released libraries (which stay untouched).

    uv run scripts/lsf_v2.py build                          # -> data/lsf_v2/model.npz (5 cross-validation folds + all stars), test on held-out stars
    uv run scripts/lsf_v2.py run SET [-j 3] [--variants ..] # pair fits with joint_fit.py -> data/lsf_v2/fits/SET/VARIANT/{lin,quad}
    Add --clean for the catalogue window cuts and a separate fits_clean/ tree. For injections use G of the observed host.

Training: the templates of both libraries, data/dpac_check/stars.csv (cross-validated) and the training stars of data/lsf_red (its holdout stars
stay unused). Residuals from a released library are modelled as splines in x times: a constant per gate and per FoV x row x strip, the charge,
steps in time per FoV, and nodes in colour. The nodes are fitted to the red stars last, with everything else fixed from the normal ones: fitted
together, the larger residuals of the red stars, which differ between CCDs, spoil the constants per CCD and the time steps. Unified variants (u) use the faint library as the base at all magnitudes.
Q = (median rate of the star) x (exposure time of the gate): the measured flux of a window also rises with its sharpness.
The variants of 2026-12-26 with the AC position on the CCD, steps common to both FoVs or a linear time term are in the git history (commit 829462d),
as are the injection sets of that day; their fits are in data/lsf_v2/fits, the model in model_first.npz.
"""
import argparse
import contextlib
import os
import runpy
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = Path(__file__).resolve().parent.parent
os.environ["GAIA_RELEASE_LSF"] = str(ROOT / "lsf")

import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from lsf_v2_release import colour_terms  # noqa: E402

OUT = ROOT / "data" / "lsf_v2"
EPOCH = ROOT / "data" / "epoch_image"
TDIR = {"bright": EPOCH / "templates_all", "faint": EPOCH / "templates_faint_all"}
LINES = {0: 4500, 12: 2900, 11: 2048, 10: 1024, 9: 512, 8: 256, 7: 128, 6: 64, 5: 32, 4: 16, 3: 8, 2: 4, 1: 2}
TDI = 0.9828e-3
KX = np.r_[[-600.0] * 4, -350, -250, np.arange(-180, 181, 30.0), 250, 350, [600.0] * 4]
NX = len(KX) - 4
# break dates common to both FoVs from dynamic programming on 14.6-day bins; the number (10) is where the held-out gain levels off.
# 2015.44, 2016.64: decontaminations, 2018.92: refocus. The two telescopes drift in opposite senses, so the profiles are per FoV.
STEPS = [2015.08, 2015.44, 2015.60, 2016.20, 2016.64, 2017.44, 2017.52, 2018.16, 2018.60, 2018.92]
RED = [1.7, 2.1, 2.5, 3.0, 3.5, 4.0, 5.0, 6.5]  # as lsf_red.py; zero at the first node
QMAX, NFOLD = 3.0, 5
# 2: Q^2; G: Q and Q^2, separately for ungated and gated windows; v: time steps per FoV; r: red nodes; m: AC position mu and mu^2 per CCD; u: one library for all magnitudes; k: colour terms
# for each CCD instead of the red nodes, fitted to stars of all colours together (as in lsf_1d.py), which costs the normal stars a little;
# c: red terms for each CCD on top of the red nodes, fitted last, so that stars with BP-RP < 1.7 keep the LSF of gvr
VARIANTS = {"gvr": "Gvr", "gvrc": "Gvrc", "gvk": "Gvk", "gvmr": "Gvmr", "ugvr": "Gvru"}
NCHARGE = {"2": 1, "G": 4}
_read, _get, _cached, _sig = L.read_windows, L.get_lsf, L.cached_lsfs, L.sig


def read_windows(fn, **kw):
    """As lsf.read_windows, with the expected charge Q [1e6 e-] and the AC position mu [-1, 1] of each window."""
    wins = _read(fn, **kw)
    if wins:
        t = np.array([LINES[int(w["gate"]) & 15] * TDI for w in wins])
        rate = np.median([np.nansum(w["p"]) for w in wins] / t)
        for w, q in zip(wins, rate * t / 1e6):
            w["Q"], w["mu"] = min(q, QMAX), ((w["tid"] & 0xFFF) - 990) / 980
    return wins


def ccd(w):
    return (w["fov"] - 1) * 70 + (w["row"] - 1) * 10 + w["strip"]


def group(w, lib, kinds):
    return ("" if "u" in kinds else lib) + L.gate_group(4 if w["gate"] < 0 else w["gate"])


def terms(w, lib, kinds, groups):
    """Values of the terms common to all CCDs for one window."""
    nq, ns, nc = sum(NCHARGE.get(k, 0) for k in kinds), 2 * len(STEPS) * ("v" in kinds), len(RED) - 1 + ("u" in kinds)
    n, g = len(groups), np.zeros(len(groups) + nq + ns + nc)
    key = group(w, lib, kinds)
    if key in groups:
        g[groups.index(key)] = 1
    q = (w["Q"], w["Q"] ** 2)[-min(nq, 2):]
    i = n + 2 * ("G" in kinds and w["gate"] != 0)
    g[i:i + len(q)] = q
    n += nq
    k = int(np.digitize(w["year"], STEPS))
    if ns:
        # deviations from the first interval, whose mean goes into the constants, plus that of FoV 2 in the per-CCD constants
        if k:
            g[n + (w["fov"] - 1) * len(STEPS) + k - 1] = 1
        n += ns
    c = w.get("bp_rp", np.nan)
    if np.isfinite(c):
        if "u" in kinds:  # the linear colour term of the base was fitted to faint templates only
            g[n] = np.clip(c, 0, RED[0]) - 0.9
        g[-len(RED) + 1:] = [np.interp(c, RED, e) for e in np.eye(len(RED))[1:]]
    return g


def local(w, kinds):
    """Values of the terms that each CCD has for itself."""
    if "k" in kinds:
        return np.r_[1.0, colour_terms(w.get("bp_rp", np.nan))]
    if "c" in kinds:
        return np.r_[1.0, colour_terms(w.get("bp_rp", np.nan))[1:]]
    return np.array([1.0, w["mu"], w["mu"] ** 2] if "m" in kinds else [1.0])


class V2:
    def __init__(self, lib, variant, fold):
        self.lib, self.kinds = lib, VARIANTS[variant]
        self.base = _cached(TDIR["faint" if "u" in self.kinds else lib])
        _cached(TDIR[lib])  # noise model of the released library for this magnitude, also for the unified variants
        with np.load(OUT / "model.npz") as m:
            self.groups = [str(x) for x in m[f"{variant}_groups"]]
            self.g, self.c = m[f"{variant}_{fold}_g"], m[f"{variant}_{fold}_c"]

    def __call__(self, w):
        base, spl = _get(self.base, w), BSpline(KX, terms(w, self.lib, self.kinds, self.groups) @ self.g + local(w, self.kinds) @ self.c[ccd(w)].reshape(-1, NX), 3)

        def f(x):
            x = np.asarray(x, float)
            z = np.clip((np.abs(x) - 540) / 60, 0, 1)
            return base(x) + spl(np.clip(x, -600, 600)) * (1 - z) ** 2 * (1 + 2 * z)
        return f


def cached_lsfs(tdir):
    """tdir = 'LIBRARY@VARIANT@FOLD', or 'LIBRARY@released'. VARIANT+n, VARIANT+w: noise from the held-out residuals of the variant,
    as A and B of the usual formula (+n) or as the measured model error against p/F (+w)."""
    lib, variant, *fold = str(tdir).split("@")
    variant, _, noise = variant.partition("+")
    base = _cached(TDIR[lib])  # also sets the noise model
    lsfs = base if variant == "released" else V2(lib, variant, fold[0])
    L.sig = _sig
    if noise:
        with np.load(OUT / "model.npz") as m:
            if noise == "n":
                L.A_REL, L.B_WIN = m[f"{variant}_noise_{lib}"]
            else:
                f, e = m[f"{variant}_error_{lib}"]
                L.sig = lambda p, F: np.sqrt(np.clip(p, 1, None) + 25 + (F * np.interp(np.log(np.clip(p / F, 1e-5, None)), np.log(f), e)) ** 2)
    return lsfs


def patch():
    L.read_windows, L.cached_lsfs = read_windows, cached_lsfs
    L.get_lsf = lambda lsfs, w, corrections=True: lsfs(w) if isinstance(lsfs, V2) else _get(lsfs, w, corrections)


# --- calibration ---------------------------------------------------------------------------------------------------
def singles(red=False):
    s = pd.read_csv(ROOT / "data/dpac_check/stars.csv")
    normal = s.bin.isin(["0.5-0.8", "0.9-1.3"])
    s = s[~normal if red else normal].reset_index(drop=True)
    return s.assign(fold=np.random.default_rng(0).permutation(len(s)) % NFOLD, lib=np.where(s.g < 11, "bright", "faint"),
                    path=[str(ROOT / f"data/dpac_check/images/{i}.parquet") for i in s.source_id])


def red_stars(holdout):
    s = pd.read_csv(ROOT / "data/lsf_red/stars.csv")
    known = set(pd.read_csv(ROOT / "data/dpac_check/stars.csv").source_id)
    s = s[(s.holdout == holdout) & ~(holdout & s.source_id.isin(known))]
    s = s.assign(lib=np.where(s.g < 11, "bright", "faint"), path=[str(ROOT / f"data/lsf_red/images/{i}.parquet") for i in s.source_id])
    return s[[Path(p).exists() for p in s.path]]


def residuals(job):
    """Per window: x, residual from the base, the base and its derivative at x (all in units of the flux), errors; for both possible bases."""
    fn, lib, fold = job
    out, off = [], np.arange(-60, 60.5, 1.0)
    wins = [w for w in read_windows(fn) if 1e4 < np.nansum(w["p"]) < 3e6 and not int(w["gate"]) & 0xF0 and np.isfinite(w["p"]).all() and len(w["p"]) == 18]
    own, faint = _cached(TDIR[lib]), _cached(TDIR["faint"])
    _cached(TDIR[lib])
    chis = []
    for w in wins:
        F = w["p"].sum()
        s, row = L.sig(w["p"], F), []
        for base in (own,) if lib == "faint" else (own, faint):
            l, x = _get(base, w), w["x"] - L.peak(w["x"], w["p"])
            M = l(x - off[:, None]) / s
            a = (M * w["p"] / s).sum(1) / (M * M).sum(1)
            chi = ((w["p"] / s - a[:, None] * M) ** 2).sum(1)
            b = int(chi.argmin())
            y = x - off[b]
            row.append((y, w["p"] / a[b] - l(y), l(y), (l(y + 1) - l(y - 1)) / 2, s / F))
        row = row * 2 if len(row) == 1 else row
        out.append((np.array(row, "f4"), w, fold, lib))
        chis.append(chi[b])
    # red stars fit the released LSF badly throughout, so outliers are judged against the star itself
    ok = np.array(chis) < max(80, 5 * np.median(chis)) if chis else []
    return [(a, {k: v for k, v in w.items() if k != "x"}, f, l) for (a, w, f, l), z in zip(out, ok) if z]


def noise_model(E, P, F, edges):
    """A and B of var = p + (A p)^2 + (B F)^2 + 25 from residuals E (in units of F), as lsf.calibrate_noise, and the model error per bin of p/F."""
    f, o = P / F[:, None], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (f >= lo) & (f < hi)
        if s.sum() < 500:
            continue
        FF = np.broadcast_to(F[:, None], f.shape)[s]
        o.append((np.median(f[s]), np.mean(E[s] ** 2) - np.mean((P[s] + 25) / FF**2)))
    o = np.array(o)
    c = np.linalg.lstsq(np.c_[o[:, 0] ** 2, np.ones(len(o))], np.clip(o[:, 1], 0, None), rcond=None)[0]
    return np.sqrt(np.clip(c, [1e-6, 1e-10], None)), np.array([o[:, 0], np.sqrt(np.clip(o[:, 1], 1e-8, None))])


def design(X):
    return BSpline.design_matrix(np.clip(X.ravel(), -599.9, 599.9), KX, 3).toarray().reshape(len(X), 18, NX).astype("f4")


def recentre(E, M, D, S):
    """Take a change of flux and position of each window out of the residuals E (linearised)."""
    a, b, c = (M * M / S**2).sum(1), (M * D / S**2).sum(1), (D * D / S**2).sum(1)
    u, v, d = (E * M / S**2).sum(1), (E * D / S**2).sum(1), a * c - b * b
    return ((c * u - b * v) / d)[:, None] * M + ((a * v - b * u) / d)[:, None] * D


def widths(r, X, src, g, colour):
    """rms over stars of the mean residual profile within 150 mas, and its projection on a width change, by magnitude and colour."""
    e = np.arange(-165, 166, 30.0)
    i, star = np.digitize(X, e) - 1, pd.factorize(src)[0]
    ok, n = (i >= 0) & (i < 11), star.max() + 1
    k = (star[:, None] * 11 + i)[ok]
    m = (np.bincount(k, r[ok], n * 11) / np.maximum(np.bincount(k, minlength=n * 11), 1)).reshape(n, 11)
    first = np.unique(star, return_index=True)[1]
    return pd.DataFrame(dict(g=g[first], c=colour[first], rms=1e3 * np.sqrt((m**2).mean(1)), centre=1e3 * m[:, 5]))


def build(j, only=None):
    s, red = singles(), singles(red=True)
    jobs = [(p, l, f) for t in (s, red) for p, l, f in zip(t.path, t.lib, t.fold)]
    jobs += [(p, l, -1) for p, l in zip(*red_stars(False)[["path", "lib"]].values.T)] + [(p, l, 9) for p, l in zip(*red_stars(True)[["path", "lib"]].values.T)]
    jobs += [(str(p), lib, -1) for lib, d in TDIR.items() for p in L.template_files(d)]
    with Pool(j) as p:
        r = [w for o in p.imap(residuals, jobs, chunksize=4) for w in o]
    A, W, fold, lib = zip(*r)
    del r
    A, fold, lib = np.array(A), np.array(fold), np.array(lib)
    P = np.array([w["p"] for w in W])
    F, C, src = P.sum(1), np.array([ccd(w) for w in W]), np.array([w["src"] for w in W])
    colour, year = np.array([w["bp_rp"] for w in W], float), np.array([w["year"] for w in W])
    G = pd.Series(src).map({int(i): g for t in (pd.read_csv(ROOT / f"data/{d}/stars.csv") for d in ("dpac_check", "lsf_red")) for i, g in zip(t.source_id, t.g)}).to_numpy(float)
    cells, test = {k: np.flatnonzero(C == k) for k in np.unique(C)}, fold >= 0
    print(f"{len(W)} windows of {len(jobs)} stars, {np.unique(src[test]).size} of them tested", flush=True)
    out, core = {}, np.abs(A[:, 0, 0]) < 150
    show = lambda name, r, X: report(name, r, X, core, test, src, G, colour, C, year)
    show("released", A[:, 0, 1], A[:, 0, 0])
    for b in (0, 1):
        X, E, M, D, S = (A[:, b, i] for i in range(5))
        B = design(X)
        BB = np.einsum("nsa,nsb->nab", B, B).reshape(len(W), -1)
        for name, kinds in VARIANTS.items():
            if ("u" in kinds) != bool(b) or (only and name not in only):
                continue
            keys = pd.Series([group(w, l, kinds) for w, l in zip(W, lib)])
            groups = sorted(k for k, n in keys[fold != 9].value_counts().items() if n >= 500)
            Z = np.array([terms(w, l, kinds, groups) for w, l in zip(W, lib)], "f4")
            Y = np.array([local(w, kinds) for w in W], "f4")
            YR = Y[:, 1:] if "c" in kinds else None  # red terms of each CCD
            Y = Y[:, :1] if "c" in kinds else Y
            nl = Y.shape[1]
            cell = {}
            for k, i in cells.items():
                for f in range(-1, NFOLD):
                    q = i[(fold[i] == f) & (("k" in kinds) | ~(colour[i] >= RED[0]))]
                    cell[k, f] = ((Y[q][:, :, None] * Y[q][:, None]).reshape(len(q), -1).T @ BB[q]).reshape(nl, nl, NX, NX).transpose(0, 2, 1, 3).reshape(nl * NX, -1)
            n, nr, blue = Z.shape[1] - len(RED) + 1, len(RED) - 1, ("k" in kinds) | ~(colour >= RED[0])

            def normal(cols, sel):
                h = np.zeros((cols.stop - cols.start, NX) * 2)
                for i in np.array_split(np.flatnonzero(sel), 8):
                    z = Z[i][:, cols]
                    m = z.shape[1]
                    h += ((z[:, :, None] * z[:, None]).reshape(len(i), -1).T @ BB[i]).reshape(m, m, NX, NX).transpose(0, 2, 1, 3)
                return h.reshape(m * NX, -1)

            def rhs(cols, y, sel):
                return (Z[sel][:, cols].T @ np.einsum("nsa,ns->na", B[sel], y[sel])).ravel()

            def inverse(h):
                return np.linalg.inv(h + 1e-3 * np.trace(h) / len(h) * np.eye(len(h)))

            nodes = "k" not in kinds
            first, last = slice(0, n), slice(n, n + nr)
            H = {f: (normal(first, blue & (fold == f)), normal(last, ~blue & (fold == f)) if nodes else np.eye(nr * NX)) for f in range(-1, NFOLD)}
            held = np.zeros_like(E)
            for f in [*range(NFOLD), "all"]:
                tr = (fold != 9) & (fold != f) if f != "all" else fold != 9
                inv1, inv2 = (inverse(sum(H[k][q] for k in H if k != f)) for q in (0, 1))
                pc, y = np.zeros_like(E), E
                for _ in range(4):  # backfitting: common terms, per-CCD constants, flux and position of each window
                    g1 = (inv1 @ rhs(first, y - pc, tr & blue)).reshape(n, NX)
                    pg, c = np.einsum("nsa,na->ns", B, Z[:, first] @ g1), np.zeros((150, nl + 2 * ("c" in kinds), NX))
                    for k, i in cells.items():
                        q = sum(cell[k, m] for m in range(-1, NFOLD) if m != f)
                        i_ = i[(tr & blue)[i]]
                        v = (Y[i_].T @ np.einsum("nsa,ns->na", B[i_], (y - pg)[i_])).ravel()
                        c[k, :nl] = np.linalg.solve(q + np.diag(np.repeat(1e-3 * np.diag(q).reshape(nl, NX).mean(1) + 1e-9, NX)), v).reshape(nl, NX)
                        pc[i] = np.einsum("nsa,na->ns", B[i], Y[i] @ c[k, :nl])
                    y = y - recentre(y - pg - pc, M + pg + pc, D, S)
                fixed, y, pg, g2, pr = pg + pc, E, 0, np.zeros((nr, NX)), 0
                for _ in range(4 * nodes):
                    g2 = (inv2 @ rhs(last, y - fixed - pr, tr & ~blue)).reshape(nr, NX)
                    pg = np.einsum("nsa,na->ns", B, Z[:, last] @ g2)
                    if YR is not None:
                        pr = np.zeros_like(E)
                        for k, i in cells.items():
                            i_ = i[(tr & ~blue)[i]]
                            q = ((YR[i_][:, :, None] * YR[i_][:, None]).reshape(len(i_), -1).T @ BB[i_]).reshape(2, 2, NX, NX).transpose(0, 2, 1, 3).reshape(2 * NX, -1)
                            v = (YR[i_].T @ np.einsum("nsa,ns->na", B[i_], (y - fixed - pg)[i_])).ravel()
                            c[k, nl:] = np.linalg.solve(q + np.diag(np.repeat(1e-3 * np.diag(q).reshape(2, NX).mean(1) + 1e-9, NX)), v).reshape(2, NX)
                            pr[i] = np.einsum("nsa,na->ns", B[i], YR[i] @ c[k, nl:])
                    y = y - recentre(y - fixed - pg - pr, M + fixed + pg + pr, D, S)
                pc, g = fixed + pr, np.vstack([g1, g2])
                out |= {f"{name}_{f}_g": g, f"{name}_{f}_c": c}
                te = fold == (9 if f == "all" else f)
                held[te] = (y - pg - pc)[te]
            out[f"{name}_groups"] = groups
            for l in TDIR:
                i = test & (colour < 1.7) & ((lib == l) | ("u" in kinds))
                out[f"{name}_noise_{l}"], _ = noise_model(held[i], P[i], F[i], [0, 0.005, 0.02, 0.05, 0.15, 0.3, 0.7])
            show(name, held, X)
            print(f"      {n} common profiles; noise A, B:", *(np.round(out[f"{name}_noise_{l}"], 4) for l in TDIR), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if only and (OUT / "model.npz").exists():  # keep the other variants
        with np.load(OUT / "model.npz") as m:
            out = {**{k: m[k] for k in m.files}, **out}
    np.savez(OUT / "model.npz", **out)


def report(name, r, X, core, test, src, G, colour, C, year):
    n = test & (colour < 1.7)
    print(f"{name:9s} normal colours, rms per window [1e-3 F]: core {1e3 * np.sqrt((r[n][core[n]] ** 2).mean()):.3f} wings {1e3 * np.sqrt((r[n][~core[n]] ** 2).mean()):.3f}")
    w = widths(r[test], X[test], src[test], G[test], colour[test])
    a, b = w[w.c < 1.7], w[w.c >= 1.7]
    e = [1.7, 2.1, 2.5, 3, 4, 5, 7]
    m = [test & (colour >= x) & (colour < y) for x, y in zip(e[:-1], e[1:])]
    print("      red, rms per window, core, by colour (1.7 2.1 2.5 3 4 5 7):", " ".join(f"{1e3 * np.sqrt((r[q][core[q]] ** 2).mean()):.2f}" for q in m))
    f = lambda t, k, e: "  ".join(f"{q.rms.median():.2f}/{q.centre.mean():+.1f}" for _, q in t.groupby(pd.cut(t[k], e), observed=False))
    print("      star mean, median rms / mean centre: by G (9 10.5 11 11.3 11.6 12.2 12.4 12.6)", f(a, "g", [9, 10.5, 11, 11.3, 11.6, 12.2, 12.4, 12.6]))
    print("      by colour (1.7 2.1 2.5 3 4 5 7)", f(b, "c", [1.7, 2.1, 2.5, 3, 4, 5, 7]), flush=True)


# --- pair fits -----------------------------------------------------------------------------------------------------
def image(d, sid):
    return next(p for p in (Path(d) / f"{sid}.{e}" for e in ("parquet", "csv")) if p.exists())


def jobs(name, clean=False):
    """(output name, image, library, fold, extra arguments) of a validation set."""
    def cuts(g):
        return [f"--g={float(g)}"] if clean else []

    if name == "singles":
        return [(str(r.source_id), r.path, r.lib, r.fold, cuts(r.g)) for r in singles().itertuples()]
    if name == "nulls":
        o = [(str(r["source_id"]), image(EPOCH / d, r["source_id"]), "bright" if r["g"] < 11 else "faint", "all", cuts(r["g"]))
             for d, f in (("nss_hosts", "inject_nss_hosts"), ("nss_hosts_bright", "inject_q_bright_hosts")) for r in Table.read(ROOT / f"selections/{f}.ecsv")]
        return o
    if name == "orb6":
        return [(str(r["source_id"]), image(EPOCH / d, r["source_id"]), lib, "all", [*cuts(r["g"]), "--orb6", str(r["name"])])
                for d, f, lib in (("calib", "calib_targets", "bright"), ("faint_orb6", "faint_orb6", "faint")) for r in Table.read(ROOT / f"data/{f}.ecsv")]
    if name == "orb6_boot":  # bootstrap errors of the calibration pairs
        return [(*j[:4], [*j[4], "--nboot", "30"]) for j in jobs("orb6", clean) if j[2] == "bright"]
    if name == "resolved":
        return [(str(r["target"]), image(EPOCH / "resolved_calib/images", r["target"]), "bright" if r["g"] < 11 else "faint", "all", cuts(r["g"]))
                for r in Table.read(ROOT / "selections/resolved_calib.ecsv")]
    if name in ("nulls_a", "nulls_b"):  # scripts/null_sample.py; two halves with the same mix of G and kind
        t = Table.read(ROOT / "selections/nulls_v2.ecsv")[int(name == "nulls_b")::2]
        return [(str(r["source_id"]), EPOCH / f"nulls_v2/{r['source_id']}.parquet", "bright" if r["g"] < 11 else "faint", "all",
                 [*cuts(r["g"]), f"--cached-colour={r['source_id']},{r['bp_rp']:.4f}"]) for r in t]
    if name == "red":
        return [(str(r["source_id"]), EPOCH / f"red_v2/{r['source_id']}.parquet", "bright" if r["g"] < 11 else "faint", "all",
                 [*cuts(r["g"]), f"--cached-colour={r['source_id']},{r['bp_rp']:.4f}"]) for r in Table.read(ROOT / "selections/red_v2.ecsv")]
    if name in ("nulls_flagged", "soar"):  # scripts/null_sample.py flagged
        return [(str(r["source_id"]), EPOCH / f"flagged_v2/{r['source_id']}.parquet", "bright" if r["g"] < 11 else "faint", "all",
                 [*cuts(r["g"]), f"--cached-colour={r['source_id']},{r['bp_rp']:.4f}"])
                for r in Table.read(ROOT / "selections/flagged_v2.ecsv") if (r["kind"] == "soar") == (name == "soar")]
    if name in ("inject_a", "inject_b", "inject_flagged"):  # one companion in each of these nulls, drawn with the released LSF
        rng, o, truth = np.random.default_rng([2027, ("inject_a", "inject_b", "inject_flagged").index(name)]), [], []
        grid = [(r, f) for r in (25, 35, 50, 75, 110, 160) for f in (0.03, 0.06, 0.12, 0.25, 0.5, 0.9)]
        for n, (sid, p, lib, _, extra) in enumerate(jobs(name.replace("inject", "nulls"), clean)):
            if n % 36 == 0:
                cell = rng.permutation(36)
            r, f = grid[cell[n % 36]]
            pa, mu, mpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 10), rng.uniform(0, 2 * np.pi)
            par = (r * np.sin(pa), r * np.cos(pa), mu * np.sin(mpa), mu * np.cos(mpa), f)
            o.append((f"inj{n:03d}_{sid}", p, lib, "all", [*extra, "--inject", *(f"{v:.3f}" for v in par), f"{lib}@released"]))
            truth.append(dict(name=o[-1][0], host=sid, rho=r, f=f, dra=par[0], ddec=par[1]))
        dest = OUT / ("fits_clean" if clean else "fits") / name
        dest.mkdir(parents=True, exist_ok=True)
        Table(rows=truth).write(dest / "truth.ecsv", overwrite=True)
        return o
    raise SystemExit(f"unknown set {name}")


def fit(job):
    d, variant, (name, img, lib, fold, extra) = job
    res = [d / variant / m / f"{name}_joint.ecsv" for m in ("lin", "quad")]
    if all(r.exists() for r in res):
        return 0
    for r in res:
        r.parent.mkdir(parents=True, exist_ok=True)
    link = d / "images" / f"{name}{Path(img).suffix}"
    link.parent.mkdir(exist_ok=True)
    with contextlib.suppress(FileExistsError):
        link.symlink_to(Path(img).resolve())
    patch()
    sys.argv = ["joint_fit.py", str(link), f"{lib}@{variant}" + ("" if variant == "released" else f"@{fold}"),
                "--noplot", "--output-dir", str(res[0].parent), "--also-quad", str(res[1].parent), *extra]
    with res[0].with_name(f"{name}.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            runpy.run_path(str(Path(__file__).with_name("joint_fit.py")), run_name="joint_fit")
        except (Exception, SystemExit) as e:  # noqa: BLE001 -- keep the batch going, the count is reported
            print("FAILED", repr(e))
            return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["build", "run"])
    ap.add_argument("set", nargs="?")
    ap.add_argument("--clean", action="store_true", help="use the catalogue window cuts for validation fits")
    ap.add_argument("-j", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["released", *VARIANTS])
    ap.add_argument("--affected", action="store_true", help="only stars with saturated or flagged windows; the fits of the others do not depend on --clean")
    ap.add_argument("--limit", type=int); ap.add_argument("--red", action="store_true", help="only stars with BP-RP > 1.7 (variants that agree for the others)"); ap.add_argument("--only", nargs="+", help="build only these variants, keep the others of model.npz")
    a = ap.parse_args()
    os.nice(10)
    if a.what == "build":
        return build(a.j, a.only)
    red = lambda x: any(str(e).startswith("--cached-colour=") and float(str(e).split(",")[1]) > RED[0] for e in x[4])
    directory = OUT / ("fits_clean" if a.clean else "fits") / a.set
    counts = pd.concat([pd.read_parquet(ROOT / f"data/{x}/gates.parquet") for x in ("xmatch", "xmatch_control")]) if a.affected else None
    hit = set(counts.source_id[counts.n_bad > 0]) if a.affected else ()
    todo = [(directory, v, x) for x in [x for x in jobs(a.set, a.clean) if (red(x) or not a.red) and (not a.affected or int(Path(x[1]).stem) in hit)][:a.limit] for v in a.variants]
    t0 = time.time()
    with Pool(a.j) as p:
        bad = sum(p.imap_unordered(fit, todo, chunksize=len(a.variants)))
    print(f"{a.set}: {len(todo)} fits, {bad} failed, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
