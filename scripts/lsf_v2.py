"""Experimental LSF with charge, CCD-position and finer time terms, on top of the released libraries (which stay untouched).

    uv run scripts/lsf_v2.py build                          # -> data/lsf_v2/model.npz (5 cross-validation folds + all stars)
    uv run scripts/lsf_v2.py run SET [-j 3] [--variants ..] # pair fits with joint_fit.py -> data/lsf_v2/fits/SET/VARIANT/{lin,quad}

Training: the templates of both libraries and the normal-colour stars of data/dpac_check/stars.csv, those in FOLDS.
Residuals from the released LSF are modelled as splines in x times: constants per library and gate, charge Q and Q^2, time steps
(all common to the CCDs), and per FoV x row x strip a constant, the AC position mu and mu^2, and a linear trend in time.
Q = (median rate of the star) x (exposure time of the gate): the measured flux of a window also rises with its sharpness.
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

OUT = ROOT / "data" / "lsf_v2"
EPOCH = ROOT / "data" / "epoch_image"
TDIR = {"bright": EPOCH / "templates_all", "faint": EPOCH / "templates_faint_all"}
LINES = {0: 4500, 12: 2900, 11: 2048, 10: 1024, 9: 512, 8: 256, 7: 128, 6: 64, 5: 32, 4: 16, 3: 8, 2: 4, 1: 2}
TDI = 0.9828e-3
KX = np.r_[[-600.0] * 4, -350, -250, np.arange(-180, 181, 30.0), 250, 350, [600.0] * 4]
NX = len(KX) - 4
STEPS = [2015.1, 2015.45, 2016.05, 2016.64, 2017.3, 2017.55, 2018.05, 2018.5, 2018.92]  # jumps of the core width, by eye
QMAX, NFOLD = 3.0, 5
# Q: charge as Q and Q^2; 2: Q^2 only; G: Q and Q^2, separately for ungated and gated windows; m: AC position; s: time steps; t: linear time per CCD
VARIANTS = {"const": "", "charge": "Q", "mu": "Qm", "steps": "Qms", "full": "Qmst", "q2s": "2s", "gqs": "Gs", "gqms": "Gms"}
NCHARGE = {"Q": 2, "2": 1, "G": 4}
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


def terms(w, lib, kinds, groups):
    """Values of the common and of the per-CCD terms for one window."""
    nq = sum(NCHARGE.get(k, 0) for k in kinds)
    g = np.zeros(len(groups) + nq + (len(STEPS) if "s" in kinds else 0))
    key = f"{lib}{L.gate_group(4 if w['gate'] < 0 else w['gate'])}"
    if key in groups:
        g[groups.index(key)] = 1
    n = len(groups)
    if nq:
        i = n + 2 * ("G" in kinds and w["gate"] != 0)
        q = (w["Q"], w["Q"] ** 2)[-min(nq, 2):]
        g[i:i + len(q)] = q
    n += nq
    k = int(np.digitize(w["year"], STEPS))
    if "s" in kinds and k:
        g[n + k - 1] = 1
    c = [1.0] + ([w["mu"], w["mu"] ** 2] if "m" in kinds else []) + ([(w["year"] - 2017.4) / 2.7] if "t" in kinds else [])
    return g, np.array(c)


class V2:
    def __init__(self, lib, variant, fold):
        self.base, self.lib, self.kinds = _cached(TDIR[lib]), lib, VARIANTS[variant]
        with np.load(OUT / "model.npz") as m:
            self.groups = [str(x) for x in m["groups"]]
            self.g, self.c = m[f"{variant}_{fold}_g"], m[f"{variant}_{fold}_c"]

    def __call__(self, w):
        g, c = terms(w, self.lib, self.kinds, self.groups)
        base, spl = _get(self.base, w), BSpline(KX, g @ self.g + c @ self.c[ccd(w)], 3)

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
def singles():
    s = pd.read_csv(ROOT / "data/dpac_check/stars.csv")
    s = s[s.bin.isin(["0.5-0.8", "0.9-1.3"])].reset_index(drop=True)
    return s.assign(fold=np.random.default_rng(0).permutation(len(s)) % NFOLD, lib=np.where(s.g < 11, "bright", "faint"),
                    path=[str(ROOT / f"data/dpac_check/images/{i}.parquet") for i in s.source_id])


def residuals(job):
    fn, lib, fold = job
    base = _cached(TDIR[lib])
    off, o = np.arange(-60, 60.5, 1.0), []
    for w in read_windows(fn):
        F = np.nansum(w["p"])
        if not 1e4 < F < 3e6 or int(w["gate"]) & 0xF0 or not np.isfinite(w["p"]).all() or len(w["p"]) != 18:
            continue
        l, s, x = _get(base, w), L.sig(w["p"], F), w["x"] - L.peak(w["x"], w["p"])
        M = l(x - off[:, None]) / s
        a = (M * w["p"] / s).sum(1) / (M * M).sum(1)
        chi = ((w["p"] / s - a[:, None] * M) ** 2).sum(1)
        b = int(chi.argmin())
        if chi[b] / 16 < 5 and a[b] > 0:
            o.append((x - off[b], w["p"] / a[b] - M[b] * s, w, fold, lib))
    return o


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


def build(j):
    s = singles()
    jobs = [(p, lib, f) for p, lib, f in zip(s.path, s.lib, s.fold)]
    jobs += [(str(p), lib, -1) for lib, d in TDIR.items() for p in L.template_files(d)]
    with Pool(j) as p:
        r = [w for o in p.imap(residuals, jobs, chunksize=4) for w in o]
    X, E, W, fold, lib = zip(*r)
    X, E, fold = np.array(X), np.array(E), np.array(fold)
    keys = pd.Series([f"{l}{L.gate_group(w['gate'])}" for w, l in zip(W, lib)])
    groups = sorted(k for k, n in keys.value_counts().items() if n >= 500)
    print(f"{len(W)} windows of {len(jobs)} stars; groups: {keys.value_counts().to_dict()}", flush=True)
    B = BSpline.design_matrix(np.clip(X.ravel(), -599.9, 599.9), KX, 3).toarray().reshape(len(W), 18, NX).astype("f4")
    BB, C = np.einsum("nsa,nsb->nab", B, B).reshape(len(W), -1), np.array([ccd(w) for w in W])
    cells = {k: np.flatnonzero(C == k) for k in np.unique(C)}

    def solve(Z, y, i):
        z, n = Z[i], Z.shape[1]
        H = ((z[:, :, None] * z[:, None]).reshape(len(z), -1).T @ BB[i]).reshape(n, n, NX, NX).transpose(0, 2, 1, 3).reshape(n * NX, -1)
        g = (z.T @ np.einsum("nsa,ns->na", B[i], y[i])).ravel()
        return np.linalg.solve(H + 1e-3 * np.trace(H) / len(g) * np.eye(len(g)), g).reshape(n, NX)

    out = dict(groups=groups)
    P, F, lb = np.array([w["p"] for w in W]), np.array([np.nansum(w["p"]) for w in W]), np.array(lib)

    def noise(name, r):
        for l in TDIR:
            _cached(TDIR[l])
            i = (fold >= 0) & (lb == l)
            ab, _ = noise_model(r[i], P[i], F[i], [0, 0.005, 0.02, 0.05, 0.15, 0.3, 0.7])
            _, err = noise_model(r[i], P[i], F[i], [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.22, 0.3, 0.7])
            out[f"{name}_error_{l}"], rms = err, err[1]
            out[f"{name}_noise_{l}"] = ab
            print(f"        noise {l:6s} A {ab[0]:.4f} B {ab[1]:.6f} (in use {L.A_REL:.4f} {L.B_WIN:.6f}); excess rms by p/F [1e-3 F]: {np.round(1e3 * rms, 2)}")

    noise("released", E)
    for name, kinds in VARIANTS.items():
        G, Z = map(np.array, zip(*(terms(w, l, kinds, groups) for w, l in zip(W, lib))))
        held = np.zeros_like(E)
        for f in [*range(NFOLD), "all"]:
            tr, pc = fold != f if f != "all" else np.ones(len(W), bool), np.zeros_like(E)
            for _ in range(3):  # backfitting
                g = solve(G, E - pc, np.flatnonzero(tr))
                pg, c = np.einsum("nsa,na->ns", B, G @ g), np.zeros((150, Z.shape[1], NX))
                for k, i in cells.items():
                    c[k] = solve(Z, E - pg, i[tr[i]])
                    pc[i] = np.einsum("nsa,na->ns", B[i], Z[i] @ c[k])
            out |= {f"{name}_{f}_g": g, f"{name}_{f}_c": c}
            if f != "all":
                held[~tr] = (E - pg - pc)[~tr]
        t, core = fold >= 0, np.abs(X) < 150
        print(f"{name:7s} held-out rms per window [1e-3 F]: core {1e3 * np.sqrt((held[t][core[t]] ** 2).mean()):.3f}"
              f" wings {1e3 * np.sqrt((held[t][~core[t]] ** 2).mean()):.3f}", flush=True)
        noise(name, held)
    t, core = fold >= 0, np.abs(X) < 150
    print(f"released {1e3 * np.sqrt((E[t][core[t]] ** 2).mean()):.3f} {1e3 * np.sqrt((E[t][~core[t]] ** 2).mean()):.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "model.npz", **out)


# --- pair fits -----------------------------------------------------------------------------------------------------
def image(d, sid):
    return next(p for p in (Path(d) / f"{sid}.{e}" for e in ("parquet", "csv")) if p.exists())


def jobs(name):
    """(output name, image, library, fold, extra arguments) of a validation set."""
    if name == "singles":
        return [(str(i), p, lib, f, []) for i, p, lib, f in s_cols(singles())]
    if name == "nulls":
        o = [(str(r["source_id"]), image(EPOCH / d, r["source_id"]), "bright" if r["g"] < 11 else "faint", "all", [])
             for d, f in (("nss_hosts", "inject_nss_hosts"), ("nss_hosts_bright", "inject_q_bright_hosts")) for r in Table.read(ROOT / f"selections/{f}.ecsv")]
        return o
    if name == "orb6":
        return [(str(r["source_id"]), image(EPOCH / d, r["source_id"]), lib, "all", ["--orb6", str(r["name"])])
                for d, f, lib in (("calib", "calib_targets", "bright"), ("faint_orb6", "faint_orb6", "faint")) for r in Table.read(ROOT / f"data/{f}.ecsv")]
    if name == "resolved":
        return [(str(r["target"]), image(EPOCH / "resolved_calib/images", r["target"]), "bright" if r["g"] < 11 else "faint", "all", [])
                for r in Table.read(ROOT / "selections/resolved_calib.ecsv")]
    if name in ("inject", "inject_rel"):  # hosts: the NSS nulls, never used for an LSF; companions drawn with the full model, or the released LSF
        rng, o, truth = np.random.default_rng(2026), [], []
        grid = [(r, f) for r in (30, 45, 70, 110) for f in (0.05, 0.15, 0.4, 0.8)]
        for n, (sid, p, lib, _, _) in enumerate(jobs("nulls") * 2):
            r, f = grid[(n * 5 + n // 16) % 16]
            pa, mu, mpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 10), rng.uniform(0, 2 * np.pi)
            par = (r * np.sin(pa), r * np.cos(pa), mu * np.sin(mpa), mu * np.cos(mpa), f)
            o.append((f"inj{n:03d}_{sid}", p, lib, "all", ["--inject", *(f"{v:.3f}" for v in par), f"{lib}@full@all" if name == "inject" else f"{lib}@released"]))
            truth.append(dict(name=o[-1][0], host=sid, rho=r, f=f, dra=par[0], ddec=par[1]))
        (OUT / "fits" / name).mkdir(parents=True, exist_ok=True)
        Table(rows=truth).write(OUT / "fits" / name / "truth.ecsv", overwrite=True)
        return o
    raise SystemExit(f"unknown set {name}")


def s_cols(s):
    return zip(s.source_id, s.path, s.lib, s.fold)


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
    ap.add_argument("-j", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["released", *VARIANTS])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    os.nice(10)
    if a.what == "build":
        return build(a.j)
    todo = [(OUT / "fits" / a.set, v, x) for x in jobs(a.set)[:a.limit] for v in a.variants]
    t0 = time.time()
    with Pool(a.j) as p:
        bad = sum(p.imap_unordered(fit, todo, chunksize=len(a.variants)))
    print(f"{a.set}: {len(todo)} fits, {bad} failed, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
