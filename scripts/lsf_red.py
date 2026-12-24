"""Extension of the empirical LSF libraries to red stars (experimental, kept apart from the released libraries).

    uv run scripts/lsf_red.py            # build from data/lsf_red/stars.csv, test on its holdout stars, write the FITS files

The released colour term is linear and stops at BP-RP = COL_MAX + COL_CLIP. Here an additive profile E(x, c) goes on top of the released
LSF (with that clipped term): E is a spline in x, piecewise linear in c between NODES and zero at the first node.

    from lsf_red import RedLSF
    lib = RedLSF("faint"); prof = lib.profile(fov=1, row=7, strip=2, gate=0, year=2016.4, bp_rp=3.4)    # as LSFLibrary, on lib.x
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from lsf_release import LSFLibrary  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "lsf_red"
NODES = np.array([1.7, 2.1, 2.5, 3.0, 3.5, 4.0, 5.0, 6.5])
KNOTS = np.r_[[-560.0] * 4, -440, -340, -260, np.arange(-200, 201, 25.0), 260, 340, 440, [560.0] * 4]
NB = len(KNOTS) - 4


class RedLSF(LSFLibrary):
    def __init__(self, name, extend=True):
        super().__init__(str(ROOT / "lsf" / f"gaia_dr4_empirical_lsf_{name}.fits"))
        self.nodes = None
        if extend:
            with fits.open(OUT / f"gaia_dr4_empirical_lsf_red_{name}.fits") as h:
                self.nodes, self.extra = h["NODES"].data.astype(float), h["EXTRA"].data.astype(float)

    def profile(self, fov, row, strip, gate, year, bp_rp=np.nan):
        p = super().profile(fov, row, strip, gate, year, bp_rp)
        if self.nodes is not None and np.isfinite(bp_rp):
            p = p + hat(bp_rp, self.nodes) @ self.extra
        return p


def hat(c, nodes=NODES):
    """Weights of the nodes for linear interpolation in colour, constant beyond the last."""
    return np.array([np.interp(c, nodes, e) for e in np.eye(len(nodes))])


def basis(x):
    b = BSpline.design_matrix(np.clip(x, KNOTS[0], KNOTS[-1] - 1e-6), KNOTS, 3).toarray()
    b[np.abs(x) >= 560] = 0
    return b


def star(a):
    """Windows of one star as arrays: positions, samples, errors and the released LSF tabulated on a 2-mas grid."""
    r, base, path = a
    lib, X, P, S, T = LSFLibrary(str(ROOT / "lsf" / f"gaia_dr4_empirical_lsf_{base}.fits")), [], [], [], []
    d = pq.read_table(path).to_pylist()
    for t in d:
        tid = int(t["transit_id"])
        if t["g_class"] > 1 or L.transit_rev(tid) < L.REV_MIN:
            continue
        nal, nac = (np.nan_to_num(L.arr(t[k])).astype(int) for k in ("n_samp_al", "n_samp_ac"))
        gates, flat, k = L.arr(t["gates"]), L.arr(t["af19_samples"]), 0
        for i in range(1, 10):
            n = nal[i] * nac[i]
            if n == 0:
                continue
            w, k = flat[k:k + n].reshape(nal[i], nac[i]), k + n
            if i == 1 or nal[i] != 18 or int(gates[i]) & 0xF0 or not np.isfinite(w).all():
                continue
            p = w.sum(1)
            j, F = int(p.argmax()), p.sum()
            if j < 2 or j > 15 or not 0 < F < 3e6:
                continue
            X.append(58.9 * (np.arange(18) - j)); P.append(p / F); S.append(lib.sigma(p, F) / F)
            T.append(lib.profile(1 + ((tid >> 15) & 3), int(t["ccd_row"]), i, int(gates[i]) & 15, L.transit_year(tid), r["bp_rp"])[::4])
    return tuple(np.array(v) for v in (X, P, S, T)) if len(X) >= 50 else None


G2 = np.arange(-650, 650.1, 2.0)
DB = basis(G2)


def centre(s, extra):
    """Best position and flux of every window for LSF + extra; returns offsets, scaled LSF, residuals and chi2."""
    X, P, S, T = s
    Tb = T + extra
    x0, best = np.zeros(len(X)), None
    off = np.arange(-60, 60.1, 4)
    row = np.arange(len(X))[:, None]

    def at(c):
        z = np.clip((X - c[:, None] + 650) / 2, 0, len(G2) - 1.001)
        j = z.astype(int)
        m = Tb[row, j] * (1 - z + j) + Tb[row, j + 1] * (z - j)
        f = (m * P / S**2).sum(1) / (m * m / S**2).sum(1)
        return ((P - f[:, None] * m) ** 2 / S**2).sum(1), f, m
    chi = np.array([at(np.full(len(X), c))[0] for c in off])
    x0 = off[chi.argmin(0)].astype(float)
    for h in (4.0, 1.0):
        a, b, c = at(x0 - h)[0], at(x0)[0], at(x0 + h)[0]
        d = a - 2 * b + c
        x0 = x0 + np.where(d > 0, np.clip(h * (a - c) / (2 * np.where(d > 0, d, 1)), -h, h), 0)
    chi, f, m = at(x0)
    return x0, f, P / f[:, None] - m, chi / 16


def normal(a):
    s, c, coef = a
    h = hat(c)
    x0, f, r, chi = centre(s, DB @ (h @ coef))
    ok = chi < 5 * np.median(chi)
    B, W = basis((s[0][ok] - x0[ok, None]).ravel()), (f[ok, None] / s[2][ok]).ravel()
    n = ok.sum()
    old = h @ coef
    BW = B * W[:, None]
    # one star, one vote: LSF errors are common to all windows of a star
    return h, BW.T @ BW / n, BW.T @ ((r[ok].ravel() + B @ old) * W) / n


def summary(a):
    s, c, coef = a
    x0, f, r, chi = centre(s, DB @ (hat(c) @ coef))
    ok = chi < 5 * np.median(chi)
    x, y = (s[0][ok] - x0[ok, None]).ravel(), r[ok].ravel()
    e = np.arange(-200, 201, 25.0)
    i = np.digitize(x, e) - 1
    prof = np.array([y[i == k].mean() for k in range(len(e) - 1)])
    return 100 * np.sqrt(np.mean(prof**2)), np.median(chi), prof


def build(pool, stars, cols, niter=5, ridge=1e-3):
    coef = np.zeros((len(NODES), NB))
    for _ in range(niter):
        A, b = np.zeros((len(NODES) * NB,) * 2), np.zeros(len(NODES) * NB)
        for h, M, v in pool.imap(normal, [(s, c, coef) for s, c in zip(stars, cols)]):
            A += np.kron(np.outer(h, h), M)
            b += np.kron(h, v)
        free = np.arange(NB, len(b))  # first node stays zero: continuity with the released libraries
        A = A[np.ix_(free, free)]
        A[np.diag_indices(len(A))] += ridge * np.median(np.diag(A)[np.diag(A) > 0])
        new = np.zeros(len(b))
        new[free] = np.linalg.solve(A, b[free])
        coef = new.reshape(len(NODES), NB)
    return coef


def main():
    os.nice(10)
    t = pd.read_csv(OUT / "stars.csv")
    t = t[[(OUT / "images" / f"{s}.parquet").exists() for s in t.source_id]]
    res = []
    with Pool(3) as pool:
        for name, g in t.groupby(np.where(t.bright, "bright", "faint")):
            S = pool.map(star, [(r, name, OUT / "images" / f"{r['source_id']}.parquet") for r in g.to_dict("records")], chunksize=4)
            g = g[[s is not None for s in S]].reset_index(drop=True)
            S = [s for s in S if s is not None]
            tr = np.flatnonzero(~g.holdout)
            coef = build(pool, [S[i] for i in tr], g.bp_rp.to_numpy()[tr])
            for lab, c in (("old", coef * 0), ("new", coef)):
                q = pool.map(summary, [(s, x, c) for s, x in zip(S, g.bp_rp)])
                g[f"rms_{lab}"], g[f"chi2_{lab}"] = [v[0] for v in q], [v[1] for v in q]
            res.append(g.assign(library=name))
            x = LSFLibrary(str(ROOT / "lsf" / f"gaia_dr4_empirical_lsf_{name}.fits")).x
            h0 = fits.PrimaryHDU()
            h0.header["LIBRARY"], h0.header["NSTARS"], h0.header["STATUS"] = name, len(tr), "experimental"
            fits.HDUList([h0, fits.ImageHDU(x, name="X"), fits.ImageHDU(NODES, name="NODES"), fits.ImageHDU(coef @ basis(x).T, name="EXTRA")]).writeto(
                OUT / f"gaia_dr4_empirical_lsf_red_{name}.fits", overwrite=True)
    res = pd.concat(res)
    res.to_csv(OUT / "test.csv", index=False, float_format="%.5g")
    res["cbin"] = pd.cut(res.bp_rp, [1.5, 1.9, 2.3, 2.7, 3.1, 3.5, 4, 5, 9])
    print("mean residual profile (rms, % of flux per sample) and reduced chi2, medians over stars")
    print(res.groupby(["library", "holdout", "cbin"], observed=True).agg(n=("rms_old", "size"), rms_old=("rms_old", "median"), rms_new=("rms_new", "median"),
          worst_new=("rms_new", "max"), chi2_old=("chi2_old", "median"), chi2_new=("chi2_new", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
