"""Residual maps for a joint-fit result: data - best single-star model vs data - best pair model.

    uv run scripts/pair_residuals.py TARGET.csv TEMPLATE_DIR   (reads TARGET_joint.ecsv)

maps(target, tdir) returns the maps for other scripts (results_gallery.py); plot(target, tdir, png) also draws them.
setup() and residual_maps() give the unsorted maps of several fits at once (site_plots.py).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

EDGES = np.arange(-400, 405, 10.0)


def setup(target, tdir):
    """joint_fit's data section for TARGET: windows, LSF tables, single-star chi2. Run with --quad, so sepv() takes
    accelerations; a linear fit is the same with zero acceleration."""
    argv = sys.argv
    sys.argv = ["joint_fit", str(target), str(tdir), "--start", "0", "0", "--quad"]
    src = open(Path(__file__).parent / "joint_fit.py").read().split("if a.start:")[0]
    g = {"__file__": str(Path(__file__).parent / "joint_fit.py")}
    try:
        exec(compile(src, "joint_fit", "exec"), g)
    finally:
        sys.argv = argv
    return g


def residual_maps(g, fits):
    """Binned residual / window flux per window (rows in joint_fit's window order): 'single' for the best single star and
    one map per fit result in FITS (name -> row of a _joint.ecsv), all binned about the single-star centre."""
    X, P, W2, TAB, lut, NW = g["X"], g["P"], g["W2"], g["TAB"], g["lut"], g["NW"]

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

    mid = 0.5 * (EDGES[1:] + EDGES[:-1])
    flux = P.sum(axis=1)[:, None]

    def rmap(R, x0):
        """mean of the samples per window and bin"""
        nb = len(mid)
        b = np.digitize(X - x0[:, None], EDGES) - 1
        ok = (b >= 0) & (b < nb)
        i = (np.arange(NW)[:, None] * nb + b)[ok]
        n = np.bincount(i, minlength=NW * nb)
        out = np.full(NW * nb, np.nan)
        out[n > 0] = np.bincount(i, R[ok], NW * nb)[n > 0] / n[n > 0]
        return out.reshape(NW, nb)

    Ms, x0s = model(np.zeros(NW), 0.0)
    out = {"single": rmap((P - Ms) / flux, x0s)}
    for name, res in fits.items():
        q = np.array([res[n] if n in res.colnames else 0.0 for n in ["dra*", "ddec", "mu_ra*", "mu_dec", "f", "acc_ra*", "acc_dec"]])
        Mp, _ = model(g["sepv"](q), q[4])
        out[name] = rmap((P - Mp) / flux, x0s)
    return out, mid


def maps(target, tdir):
    """Both maps for the fit in TARGET_joint.ecsv, rows sorted by scan angle."""
    res = Table.read(str(Path(target).with_suffix("")) + "_joint.ecsv")[0]
    g = setup(target, tdir)
    m, mid = residual_maps(g, {"pair": res})
    theta = np.array([w["theta"] for w in g["wins"]])
    o = np.argsort(theta)
    return dict(single=m["single"][o], pair=m["pair"][o], theta=theta[o], mid=mid, nw=g["NW"], chi2_single=g["chi_single"],
                chi2_pair=res["chi2"], rho=res["rho"], pa=res["pa"], f=res["f"])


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
