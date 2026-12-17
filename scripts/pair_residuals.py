"""Residual maps for a joint-fit result: data - best single-star model vs data - best pair model.

    uv run scripts/pair_residuals.py TARGET.csv TEMPLATE_DIR   (reads TARGET_joint.ecsv)

maps(target, tdir) returns the maps for other scripts (results_gallery.py); plot(target, tdir, png) also draws them (site_plots.py).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

EDGES = np.arange(-400, 405, 10.0)


def maps(target, tdir):
    res = Table.read(str(Path(target).with_suffix("")) + "_joint.ecsv")[0]
    quad = "acc_ra*" in res.colnames
    argv = sys.argv
    sys.argv = ["joint_fit", str(target), str(tdir), "--start", "0", "0"] + (["--quad"] if quad else [])
    src = open(Path(__file__).parent / "joint_fit.py").read().split("if a.start:")[0]
    g = {"__file__": str(Path(__file__).parent / "joint_fit.py")}
    try:
        exec(compile(src, "joint_fit", "exec"), g)
    finally:
        sys.argv = argv
    q = np.array([res[n] for n in ["dra*", "ddec", "mu_ra*", "mu_dec", "f"] + (["acc_ra*", "acc_dec"] if quad else [])])
    X, P, W2, TAB, lut, NW = g["X"], g["P"], g["W2"], g["TAB"], g["lut"], g["NW"]
    theta = np.degrees(np.arctan2(g["S"], g["C"])) % 360

    def model(wsep, f):
        """best-fit model per window (same profiling as the fitter, re-done here to keep the model)."""
        lo = np.minimum(g["PK"], g["PK"] - wsep) - 40; hi = np.maximum(g["PK"], g["PK"] - wsep) + 40
        best = np.full(NW, np.inf); M = np.zeros_like(P); x0b = np.zeros(NW)
        for x0 in np.linspace(0, 1, 121):
            xx = lo + (hi - lo) * x0
            u = X - xx[:, None]
            m = (lut(TAB, u) + f * lut(TAB, u - wsep[:, None])) / (1 + f)
            F = np.sum(m * P * W2, axis=1) / np.sum(m * m * W2, axis=1)
            c = np.sum((F[:, None] * m - P) ** 2 * W2, axis=1)
            k = c < best
            best[k] = c[k]; M[k] = F[k, None] * m[k]; x0b[k] = xx[k]
        return M, x0b

    Ms, x0s = model(np.zeros(NW), 0.0)
    Mp, x0p = model(g["sepv"](q), q[4])
    F = P.sum(axis=1)
    mid = 0.5 * (EDGES[1:] + EDGES[:-1])

    def rmap(R, x0):
        out = np.full((NW, len(mid)), np.nan)
        for k in range(NW):
            b = np.digitize(X[k] - x0[k], EDGES) - 1
            for j in np.unique(b):
                if 0 <= j < len(mid):
                    out[k, j] = np.mean(R[k][b == j])
        return out

    o = np.argsort(theta)
    A = rmap((P - Ms) / F[:, None], x0s)[o]; B = rmap((P - Mp) / F[:, None], x0s)[o]
    return dict(single=A, pair=B, theta=theta[o], mid=mid, nw=NW, chi2_single=g["chi_single"], chi2_pair=res["chi2"],
                rho=res["rho"], pa=res["pa"], f=res["f"])


def plot(target, tdir, png=None):
    """Draw both maps to PNG (default TARGET_pairresid.png); returns the maps."""
    m = maps(target, tdir)
    A, B, NW = m["single"], m["pair"], m["nw"]
    v = np.nanpercentile(np.abs(A), 98)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for a_, M_, t_ in ((ax[0], A, f"data − best single star   (χ² {m['chi2_single']:.0f})"),
                       (ax[1], B, f"data − best pair model   (χ² {m['chi2_pair']:.0f})")):
        im = a_.imshow(M_, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
                       extent=[EDGES[0], EDGES[-1], 0, NW], interpolation="nearest")
        a_.set_title(t_, fontsize=10); a_.set_xlabel("AL offset from single-star centre [mas]")
    ax[0].set_yticks(np.arange(NW)[::40] + 0.5, [f"{v_:.0f}°" for v_ in m["theta"][::40]])
    ax[0].set_ylabel("window, sorted by scan angle")
    plt.colorbar(im, ax=ax, label="residual / window flux")
    fig.suptitle(f"{Path(target).stem}: ρ={m['rho']:.1f} mas, PA={m['pa']:.1f}°, f={m['f']:.2f}")
    fig.savefig(png or str(Path(target).with_suffix("")) + "_pairresid.png", dpi=110)
    plt.close(fig)
    return m


if __name__ == "__main__":
    m = plot(sys.argv[1], sys.argv[2])
    A, B = m["single"], m["pair"]
    print("rms single:", np.nanstd(A[:, np.abs(m["mid"]) < 250]).round(4), " rms pair:", np.nanstd(B[:, np.abs(m["mid"]) < 250]).round(4))
