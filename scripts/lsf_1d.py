"""LSF of the 1-D windows (G > 13): the v2 library plus small corrections, from the single stars of scripts/faint_fields.py and the M dwarfs of scripts/faint_red.py.

    uv run scripts/lsf_1d.py windows [-j 4]   # -> data/faint/windows.npz
    uv run scripts/lsf_1d.py build            # compare sets of terms on held-out stars, write data/faint/lsf_1d.npz
    uv run scripts/lsf_1d.py refine           # run twice after build
    uv run scripts/lsf_1d.py export           # -> lsf/v2/gaia_dr4_empirical_lsf_v2_1d.fits, for the reader lsf_v2_release.py

The pinned gvr base also supplies the injected companion profiles. The later gvrc release has its own CCD colour corrections.
Position, flux and background of each window are free, so they are projected out of the residuals before the corrections are fitted. The background cannot be ignored as in the 2-D windows.
The colour terms are per CCD, 4 profiles each with the constant. A red correction common to all CCDs, as in v2, does nothing: the two telescopes need nearly opposite ones. (That is why in v2 the red stars had to be fitted last,
or they spoiled the rest.)
"""
import argparse
import hashlib
import sys
import time
from multiprocessing import Pool, get_context
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from lsf_v2_release import LSF2, colour_terms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "faint"
KX = np.r_[[-600.0] * 4, -350, -250, np.arange(-180, 181, 30.0), 250, 350, [600.0] * 4]  # as lsf_v2.py
NX, NFOLD, NMAX = len(KX) - 4, 5, 300
NODES = {18: [13.0, 14.0, 15.0, 16.0], 12: [16.0, 17.0, 18.0, 19.5]}  # G nodes per window class (AL samples)
NOISE = (0.007, 0.0015)  # A, B: model error of these windows; those of the v2 library (0.023, 0.0086) would swamp the photon noise
VARIANTS = {"v2": "", "G+ccd+steps": "gcs", "G+ccd+colour": "gck", "G+ccd+colour+steps": "gcks"}  # c: constant per CCD, k: colour terms per CCD, s: time steps, t: charge transfer

V2 = ROOT / "lsf/calibration/gvr_faint.fits"  # gvr from 10edcd0, before the 2-D CCD colour terms
BASE_SHA256 = "32a4748127b4067f4b1523bb427b69e20f589b16b8afdd9e7b90697fae8955d3"
FILE = ROOT / "lsf/v2/gaia_dr4_empirical_lsf_v2_1d.fits"
ADOPTED = "G+ccd+colour+steps"  # charge-transfer terms gain nothing


class LSF1D:
    """profiles(o): LSFs (windows, grid) on self.x for many ungated windows at once, as LSF2.profile gives them one by one. o: dict of arrays fov, row, strip, year, G, c (BP-RP), n (samples)."""

    def __init__(self, path=FILE):
        if path == V2 and hashlib.sha256(V2.read_bytes()).hexdigest() != BASE_SHA256:
            raise ValueError(f"{V2}: the 1-D calibration and injections require the original gvr library")
        self.lib = lib = LSF2(path)
        self.x, get = lib.x, lambda k, i: lib.part.get((k, str(i)), np.zeros(len(lib.x)))
        ny, ns = len(lib.year_edges) + 1, len(lib.steps) + 1
        self.fixed = np.array([[[get("base", f"{f}{r}{s}") + get("gate", "0") for s in range(2, 10)] for r in range(1, 8)] for f in (1, 2)]).reshape(112, -1)
        self.time = np.array([[get("year", y) + get("step", f"{f}:{k}") for k in range(ns)] for f in (1, 2) for y in range(ny)]).reshape(2, ny, ns, -1)
        self.colour = np.array([[[[get(f"ccol{i}", f"{f}{r}{s}") for s in range(2, 10)] for r in range(1, 8)] for f in (1, 2)] for i in (1, 2, 3)]).reshape(3, 112, -1) if ("ccol2", "112") in lib.part else None
        self.terms = np.array([get("Q", "ungated"), get("Q2", "ungated"), get("colour", "D"), get("colour", "L"), *(get("red", i) for i in range(1, len(lib.nodes))),
                               *(get(f"mag{n}", i) for n, e in lib.mag.items() for i in range(len(e)))])

    def parts(self, o):
        lib = self.lib; q = np.minimum(rate(o["G"]) / 1e6, lib.qmax); c = np.where(np.isfinite(o["c"]), o["c"], lib.c0)
        z = np.stack([q, q * q, np.clip(c, lib.cmin - lib.clip, lib.cmax + lib.clip) - lib.c0, np.clip(c, 0, lib.nodes[0]) - 0.9,
                      *(np.interp(c, lib.nodes, e) for e in np.eye(len(lib.nodes))[1:]), *(np.interp(o["G"], e, h) * (o["n"] == n) for n, e in lib.mag.items() for h in np.eye(len(e)))], 1)
        p = self.fixed[ccd(o["fov"], o["row"], o["strip"])] + self.time[o["fov"] - 1, np.digitize(o["year"], lib.year_edges), np.digitize(o["year"], lib.steps)] + z @ self.terms
        return p if self.colour is None else p + np.einsum("kw,kwx->wx", colour_terms(o["c"]), self.colour[:, ccd(o["fov"], o["row"], o["strip"])])

    def profiles(self, o):
        p = self.parts(o); return p * 58.9 / ((self.x[1] - self.x[0]) * p.sum(1))[:, None]


def rate(G):
    """Expected flux of an ungated window [e-]."""
    return 10 ** (0.4 * (18.12 - G)) * 4500


def ccd(fov, row, strip):
    return ((fov - 1) * 7 + row - 1) * 8 + strip - 2


def look(T, x0, dx, u):
    """T[window, grid] at u[window, sample], linear."""
    g = np.clip((u - x0) / dx, 0, T.shape[1] - 1.001); i = g.astype(int); y = g - i; w = np.arange(len(u))[:, None]
    return T[w, i] * (1 - y) + T[w, i + 1] * y


def single(T, x, X, P, V, it=10):
    """x0, F, b and the residuals of a single star; T: profiles on the grid x."""
    n = np.isfinite(P).sum(1); r = np.arange(len(P)); P0 = np.nan_to_num(P); d = X[:, 1] - X[:, 0]
    j = np.clip(P0.argmax(1), 1, n - 2); y0, y1, y2 = (np.log(np.clip(P0[r, j + k], 1, None)) for k in (-1, 0, 1)); h = y0 - 2 * y1 + y2
    x0 = X[r, j] + np.where(h < 0, np.clip(0.5 * (y0 - y2) / np.where(h < 0, h, -1), -0.6, 0.6), 0) * d
    dx = x[1] - x[0]; D = np.gradient(T, dx, axis=1)
    for k in range(it):
        u = np.nan_to_num(X - x0[:, None], nan=1e4); l, dl = look(T, x[0], dx, u), look(D, x[0], dx, u); A = np.stack([l, np.ones_like(l)], -1)
        q = np.linalg.solve(np.einsum("wsi,ws,wsj->wij", A, V, A) + 1e-12 * np.eye(2), np.einsum("wsi,ws,ws->wi", A, V, P0)[..., None])[..., 0]
        res = P0 - np.einsum("wsi,wi->ws", A, q); J = np.stack([l, np.ones_like(l), -dl * q[:, :1]], -1)
        if k < it - 1:
            st = np.linalg.solve(np.einsum("wsi,ws,wsj->wij", J, V, J) + 1e-9 * np.eye(3), np.einsum("wsi,ws,ws->wi", J, V, res)[..., None])[..., 0]
            x0 = x0 + np.clip(st[:, 2], -20, 20)
    return x0, q[:, 0], q[:, 1], res * (V > 0), J, u


def rows_to_windows(rows, G, C, rng=None):
    """1-D windows AF2-AF9 of parquet rows as arrays padded to 18 samples (NaN)."""
    o = {k: [] for k in "src tid fov row strip year th n".split()}; X, P = [], []
    for r in rows:
        if r["g_class"] < 2 or L.transit_rev(r["transit_id"]) < L.REV_MIN:
            continue
        for i in range(2, 10):
            n, g = r["n_samp_al"][i], r["gates"][i]
            if n not in NODES or r["n_samp_ac"][i] != 1 or g or not np.isfinite(r["sample_pos_al"][i]):
                continue
            p = np.asarray(r["af19_samples"][i - 1], float)
            if len(p) != n or not np.isfinite(p).all() or not 2 <= p.argmax() <= n - 3:
                continue
            for k, v in zip(o, (r["source_id"], r["transit_id"], 1 + ((r["transit_id"] >> 15) & 3), r["ccd_row"], i, L.transit_year(r["transit_id"]), r["scan_pos_angle"][i], n)):
                o[k].append(v)
            a = np.full(18, np.nan); a[:n] = p; P.append(a); a = np.full(18, np.nan); a[:n] = r["sample_pos_al"][i] + r["sample_size_al"][i] * np.arange(n); X.append(a)
    o = {k: np.array(v) for k, v in o.items()} | dict(X=np.array(X), P=np.array(P))
    if len(X):
        o["G"], o["c"] = np.array([G[s] for s in o["src"].tolist()]), np.array([C[s] for s in o["src"].tolist()])
        if rng is not None:
            k = rng.random(len(o["src"])); s = np.lexsort((k, o["src"])); _, first, cnt = np.unique(o["src"][s], return_index=True, return_counts=True)
            s = np.sort(s[np.arange(len(s)) - np.repeat(first, cnt) < NMAX]); o = {k: v[s] for k, v in o.items()}
    return o


def singles(f):
    t = Table.read(f); a = {k: np.ma.filled(t[k].astype(float), np.nan) for k in ("g", "bp_rp", "ruwe", "mp", "hamp")}
    ok = (a["g"] > 13) & (a["g"] < 19.6) & (a["ruwe"] < 1.12) & (a["mp"] == 0) & np.isfinite(a["bp_rp"])
    for lo in np.arange(13, 20):  # RUWE is blind to faint pairs, so the more elongated half goes too
        m = ok & (a["g"] >= lo) & (a["g"] < lo + 1); ok &= ~m | (a["hamp"] < np.nanmedian(a["hamp"][m]) if m.any() else True)
    return dict(zip(t["source_id"][ok].tolist(), a["g"][ok])), dict(zip(t["source_id"][ok].tolist(), a["bp_rp"][ok]))


def field(f):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    G, C = singles(f.with_suffix(".ecsv")); t = pq.read_table(f)
    o = rows_to_windows(t.filter(pc.is_in(t["source_id"], pa.array(list(G)))).to_pylist(), G, C, np.random.default_rng(0))
    return o | dict(field=np.full(len(o["src"]), f.stem))


def variance(P, F):
    return np.where(np.isfinite(P), 1 / (np.clip(np.nan_to_num(P), 1, None) + 25 + (NOISE[0] * np.nan_to_num(P)) ** 2 + (NOISE[1] * F[:, None]) ** 2), 0.0)


def red_stars(k):
    """Every 8th of the training stars of scripts/faint_red.py."""
    import pyarrow.parquet as pq
    t = Table.read(ROOT / "selections/faint_red.ecsv"); t = t[t["role"] == "train"][k::8]; o = []
    for s, g, c in zip(t["source_id"].tolist(), t["g"], t["bp_rp"]):
        if (f := OUT / "red" / f"{s}.parquet").exists():
            x = rows_to_windows(pq.read_table(f).to_pylist(), {s: float(g)}, {s: float(c)}, np.random.default_rng(s % 2**32))
            if len(x["src"]):
                o.append(x)
    o = {k: np.concatenate([x[k] for x in o]) for k in o[0]}; return o | dict(field=np.full(len(o["src"]), "red"))


def pairs():
    """Template stars that scripts/faint_candidates.py nulls found to be pairs."""
    import json
    o = [json.loads(f.read_text()) for f in (OUT / "null_fits").glob("*.json")]; return [r["id"] for r in o if "linear" in r and r["linear"]["gain"] > 1 and r["linear"]["rho"] > 40]


def windows(j):
    with Pool(j) as p:
        o = p.map(field, sorted((OUT / "fields").glob("*.parquet")), chunksize=1) + p.map(red_stars, range(8), chunksize=1)
    bad = pairs(); o = [{k: v[~np.isin(x["src"], bad)] for k, v in x.items()} for x in o]
    o = {k: np.concatenate([x[k] for x in o]) for k in o[0]}; np.savez(OUT / "windows.npz", **o)
    s, i = np.unique(o["src"], return_index=True); print(len(o["src"]), "windows of", len(s), "stars; G", np.histogram(o["G"][i], range(13, 21))[0], "BP-RP > 1.7, 2.5:", (o["c"][i] > 1.7).sum(), (o["c"][i] > 2.5).sum())


def terms(o, kinds, steps):
    z = []
    if "g" in kinds:
        for n, e in NODES.items():
            z += [np.interp(o["G"], e, h) * (o["n"] == n) for h in np.eye(len(e))]
    if "s" in kinds:
        k = np.digitize(o["year"], steps); z += [(o["fov"] == f) * (k == i) for f in (1, 2) for i in range(1, len(steps) + 1)]
    if "t" in kinds:
        t = (o["year"] - 2017.5) / 2.5; z += [t * (o["G"] - 13) / 6, t * ((o["G"] - 13) / 6) ** 2]
    return np.array(z, "f4").T.reshape(len(o["G"]), -1)


def local(o, kinds):
    """Values of the terms that each CCD has for itself: a constant and three in colour."""
    c = colour_terms(o["c"]).T.astype("f4"); return np.c_[np.ones(len(c), "f4"), c if "k" in kinds else 0 * c]


class Trained(LSF1D):
    """v2 plus the corrections as fitted (lsf_1d.npz)."""

    def __init__(self, variant=ADOPTED):
        super().__init__(V2); self.kinds = VARIANTS[variant]
        with np.load(OUT / "lsf_1d.npz") as m:
            self.g, self.c = (m[f"{variant}_{k}"] for k in "gc")
        x = np.abs(self.x); z = np.clip((x - 540) / 60, 0, 1)
        self.B = BSpline.design_matrix(np.clip(self.x, -599.9, 599.9), KX, 3).toarray() * ((1 - z) ** 2 * (1 + 2 * z))[:, None]

    def parts(self, o):
        return super().parts(o) + (terms(o, self.kinds, self.lib.steps) @ self.g + np.einsum("wk,wkb->wb", local(o, self.kinds), self.c[ccd(o["fov"], o["row"], o["strip"])])) @ self.B.T


def export():
    """The constants per CCD and the time steps go into the parts of the v2 file, the nodes in G and the colour terms per CCD are new parts."""
    import subprocess
    from astropy.io import fits
    m = Trained(); lib, parts = m.lib, dict(m.lib.part); g, i = m.g @ m.B.T, sum(map(len, NODES.values()))
    parts |= {(f"mag{n}", str(k)): g[j] for j, (n, k) in enumerate((n, k) for n, e in NODES.items() for k in range(len(e)))}
    for f in (1, 2):
        for r in range(1, 8):
            for s in range(2, 10):
                c = m.c[ccd(f, r, s)] @ m.B.T; parts["base", f"{f}{r}{s}"] = parts["base", f"{f}{r}{s}"] + c[0]; parts |= {(f"ccol{k}", f"{f}{r}{s}"): c[k] for k in (1, 2, 3)}
        for k in range(len(lib.steps)):
            parts["step", f"{f}:{k + 1}"] = parts["step", f"{f}:{k + 1}"] + g[i + (f - 1) * len(lib.steps) + k]
    code = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    with fits.open(V2) as h:
        h[0].header.update(LIBRARY="1d", VARIANT="gvr+1d", NOISE_A=NOISE[0], NOISE_B=NOISE[1], CODE=code, BASESHA=BASE_SHA256); del h[0].header["COMMENT"]
        import lsf_v2_release
        for line in lsf_v2_release.__doc__.splitlines():
            h[0].header.add_comment(line.replace("^", "**"))
        t = fits.BinTableHDU.from_columns([fits.Column("KIND", "7A", array=[k[0] for k in parts]), fits.Column("ID", "8A", array=[k[1] for k in parts]), fits.Column("PROFILE", f"{len(lib.x)}E", array=np.array(list(parts.values())))], name="PARTS")
        fits.HDUList([h[0], h["X"], t, h["STEPS"], h["NODES"], h["YEDGES"], *(fits.ImageHDU(np.array(e), name=f"MAG{n}") for n, e in NODES.items())]).writeto(FILE, overwrite=True)
    z = np.load(OUT / "windows.npz"); i = np.random.default_rng(0).choice(len(z["src"]), 1500, replace=False); o = {k: z[k][i] for k in ("fov", "row", "strip", "year", "G", "c", "n")}
    a, new = m.profiles(o), LSF1D(FILE); b = new.profiles(o)
    one = np.array([new.lib.profile(o["fov"][j], o["row"][j], o["strip"][j], 0, o["year"][j], rate(o["G"][j]) / 1e6, o["c"][j], g=o["G"][j], samples=o["n"][j]) for j in range(300)])
    print(f"{FILE}: {len(parts)} profiles, {FILE.stat().st_size / 1e6:.1f} MB; largest difference to the fit {np.abs(a - b).max():.1e}, single against many windows {np.abs(one - b[:300]).max():.1e} (peak ~0.3)")


def build(refine=False):
    """refine: a second step, linearised around the adopted LSF instead of v2; adds to its corrections."""
    t0 = time.time(); o = dict(np.load(OUT / "windows.npz")); B = LSF1D(V2); n = len(o["src"]); chunks = np.array_split(np.arange(n), max(n // 20000, 1))
    A, y, U, R = np.zeros((n, 18, NX), "f4"), np.zeros((n, 18), "f4"), np.zeros((n, 18), "f4"), np.zeros((n, 18), "f4"); chi, F, W = np.zeros(n), np.zeros(n), np.zeros((n, 18), "f4")
    lib = Trained() if refine else None
    for i in chunks:
        q = {k: v[i] for k, v in o.items()}; T = (lib if refine else B).profiles(q); V = variance(q["P"], rate(q["G"]))
        x0, f, b, res, J, u = single(T, B.x, q["X"], q["P"], V); s = np.sqrt(V)
        D = BSpline.design_matrix(np.clip(u, -599.9, 599.9).ravel(), KX, 3).toarray().reshape(len(i), 18, NX) * f[:, None, None]
        K = J * s[..., None]; H = np.linalg.solve(np.einsum("wsi,wsj->wij", K, K) + 1e-9 * np.eye(3), K.transpose(0, 2, 1))
        pr = lambda v: v - np.einsum("wsi,wi...->ws...", K, np.einsum("wis,ws...->wi...", H, v))
        A[i], y[i], chi[i], F[i], U[i], R[i], W[i] = pr(D * s[..., None]), pr(res * s), (res**2 * V).sum(1) / (q["n"] - 3), f, u, res / f[:, None], V * f[:, None] ** 2
    # bright red stars fit v2 badly throughout, so outliers are judged against the star itself
    who = np.unique(o["src"], return_inverse=True)[1]; order = np.lexsort((np.nan_to_num(chi, nan=99), who)); first, cnt = np.unique(who[order], return_index=True, return_counts=True)[1:]; typical = chi[order][first + cnt // 2]
    ok = np.isfinite(chi) & (chi < np.maximum(4, 4 * typical[who])) & (F > 0.5 * rate(o["G"])); print(f"{n} windows, {1 - ok.mean():.1%} outliers, {time.time() - t0:.0f} s", flush=True)
    srcs, star = np.unique(o["src"], return_inverse=True); fold = np.random.default_rng(1).permutation(len(srcs))[star] % NFOLD; k = ccd(o["fov"], o["row"], o["strip"])
    blue = o["c"] < 1.7; steps = B.lib.steps; out = {}

    # The projection hides a shift, a flux change and a constant in the corrections, and the fit would let them grow. A shift a added to a real profile narrows it by a^2, so each
    # correction is constrained to contain none: penalty on its components along l', l and 1.
    x = np.arange(-400, 401, 2.0); l = np.interp(x, B.x, (B.fixed + B.time.mean((0, 1, 2))).mean(0)); M = np.stack([l, np.gradient(l, x), np.ones_like(l)], 1)
    S = BSpline.design_matrix(x, KX, 3).toarray(); w = np.sqrt(l.clip(0) + 1e-3 * l.max())[:, None]; N = np.linalg.lstsq(M * w, S * w, rcond=None)[0] * np.abs(M).max(0)[:, None]; NN = N.T @ N; NN *= NX / np.trace(NN)

    def solve(Z, r, sel):
        """Common profiles g[term, NX] by least squares."""
        m = Z.shape[1]; h, v = np.zeros((m * m, NX * NX)), np.zeros((m, NX))
        for i in np.array_split(np.flatnonzero(sel), 12):
            BB = np.einsum("wsa,wsb->wab", A[i], A[i]).reshape(len(i), -1); h += (Z[i][:, :, None] * Z[i][:, None]).reshape(len(i), -1).T.astype(float) @ BB; v += Z[i].T @ np.einsum("wsa,ws->wa", A[i], r[i])
        h = h.reshape(m, m, NX, NX).transpose(0, 2, 1, 3).reshape(m * NX, -1); t = np.trace(h) / len(h); return np.linalg.solve(h + 1e-4 * t * np.eye(len(h)) + 10 * t * np.kron(np.eye(m), NN), v.ravel()).reshape(m, NX)

    use = lambda c: np.einsum("wsa,wa->ws", A, c.astype("f4"))
    def fit(kinds, tr):
        Z, Y = terms(o, kinds, steps), local(o, kinds); g, c = np.zeros((Z.shape[1], NX)), np.zeros((112, Y.shape[1], NX)); pg = pc = np.zeros_like(y); pl = Y.shape[1] if "k" in kinds else 1
        for _ in range(4):  # backfitting: common terms, terms of each CCD
            g = solve(Z, y - pc, tr); pg = use(Z @ g)
            for j in range(112):
                i = np.flatnonzero((k == j) & tr)
                if len(i) > 200:
                    h, v = np.zeros((pl * NX, pl * NX)), np.zeros(pl * NX)
                    for q in np.array_split(i, len(i) // 4000 + 1):
                        a = (A[q][:, :, None, :] * Y[q][:, None, :pl, None]).reshape(-1, pl * NX); h += a.T @ a; v += a.T @ (y - pg)[q].ravel()
                    d = np.repeat(np.array([np.trace(h[n * NX:(n + 1) * NX, n * NX:(n + 1) * NX]) / NX for n in range(pl)]), NX); c[j, :pl] = np.linalg.solve(h + np.diag(3e-3 * d) + 10 * np.sqrt(np.outer(d, d)) * np.kron(np.eye(pl), NN), v).reshape(pl, NX)
            pc = use(np.einsum("wk,wkb->wb", Y, c[k]))
        return g, c, Z @ g + np.einsum("wk,wkb->wb", Y, c[k])

    edges = np.arange(-165, 166, 30.0); h = np.digitize(U, edges) - 1; inside = (h >= 0) & (h < 11) & ok[:, None]; half = np.unique(o["tid"], return_inverse=True)[1] % 2; cell = ((star + half * len(srcs))[:, None] * 11 + h)[inside]; first = np.unique(star, return_index=True)[1]; ns = len(srcs)
    def report(name, held):
        r = y - use(held); c2 = (r**2).sum(1) / (o["n"] - 3)
        q = R - np.einsum("wsa,wa->ws", A, held.astype("f4")) / np.sqrt(np.maximum(W, 1e-30))  # residual / F, nuisance terms taken out
        # systematic part of the mean profile of a star: product of the means of two halves of its transits, free of noise bias
        s0 = np.bincount(cell, W[inside], 2 * ns * 11); m = (np.bincount(cell, (W * q)[inside], 2 * ns * 11) / np.maximum(s0, 1e-9)).reshape(2, ns, 11)
        ex = (m[0] * m[1]).mean(1); G, c = o["G"][first], o["c"][first]; good = np.bincount(star, ok) > 100
        f = lambda s: f"{1e3 * np.sign(np.median(ex[s])) * np.sqrt(abs(np.median(ex[s]))):5.2f}/{1e3 * np.sqrt(np.clip(np.percentile(ex[s], 90), 0, None)):4.2f}" if s.sum() > 8 else "   -     "
        w = lambda a, b: np.mean(c2[ok & blue & (o["G"] >= a) & (o["G"] < b)])
        return (f"{name:16s} chi2/dof G 13-14 {w(13, 14):.3f} 14-15 {w(14, 15):.3f} 15-16 {w(15, 16):.3f} 16-17 {w(16, 17):.3f} 17-18 {w(17, 18):.3f} 18-19.6 {w(18, 19.6):.3f} | red, G < 17 {np.mean(c2[ok & ~blue & (o["G"] < 17)]):.3f}\n{'':16s} star mean, excess over noise, median/90 % [1e-3 F]: " + " ".join(f([(good & (c < 1.7) & (G >= a) & (G < a + 1))][0]) for a in range(13, 19)) + "  | red, G < 17, BP-RP 1.7 2.1 2.5 3 3.5 4.5 7: " + " ".join(f(good & (G < 17) & (c >= a) & (c < b)) for a, b in ((1.7, 2.1), (2.1, 2.5), (2.5, 3), (3, 3.5), (3.5, 4.5), (4.5, 7))))

    def one(name):
        kinds, held = VARIANTS[name], np.zeros((n, NX))
        if not kinds:
            return report(name, held), {}
        for f in range(NFOLD):
            held[fold == f] = fit(kinds, ok & (fold != f))[2][fold == f]
        g, c, _ = fit(kinds, ok); return report(name, held), {f"{name}_g": g, f"{name}_c": c}

    if refine:
        g, c, _ = fit(VARIANTS[ADOPTED], ok); out = {f"{ADOPTED}_g": lib.g + g, f"{ADOPTED}_c": lib.c + c}
        print(report("before refining", np.zeros((n, NX)))); print("rms change of the common profiles, core [1e-3]", np.round(1e3 * np.sqrt(((g @ S.T)[:, np.abs(x) < 150] ** 2).mean(1)).max(), 2)); print("largest change of the common profiles [1e-3]", 1e3 * np.abs(g).max().round(5), f"{time.time() - t0:.0f} s"); return np.savez(OUT / "lsf_1d.npz", **out)
    global _one
    _one = one
    with get_context("fork").Pool(3) as p:  # the arrays are shared, not copied
        for name, (text, d) in zip(VARIANTS, p.imap(_call, VARIANTS)):
            print(text, flush=True); out |= d
    print(f"{time.time() - t0:.0f} s"); np.savez(OUT / "lsf_1d.npz", **out)


def _call(name):
    return _one(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["windows", "build", "refine", "export"]); ap.add_argument("-j", type=int, default=3); a = ap.parse_args()
    windows(a.j) if a.what == "windows" else export() if a.what == "export" else build(a.what == "refine")
