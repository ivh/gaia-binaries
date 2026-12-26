"""Figures 2 and 3 of the paper: the single-star stack with its residual floor, and the geometry check with two
DR4-resolved pairs. Residuals are shown per transit at the true scan angle.

    uv run scripts/fig_firstlook.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
import lsf_v2  # noqa: E402

D = Path("data/epoch_image"); OUT = Path("paper/figs")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
TW = 6.69  # A&A text width [in]: drawn at printed size
lsf_v2.patch()
LIB = L.cached_lsfs("faint@gvr@all")   # all three stars have G >= 11
XB = np.arange(-600, 601, 20.0)          # residual bins [mas]
VMAX = 0.02


def fit_window(w, lsf, x0_guess):
    """x0 (grid +-60 mas, 0.5 mas) and flux F (linear) for one window under a given LSF."""
    best = (np.inf, 0, 0)
    for x0 in x0_guess + np.arange(-60, 60.01, 0.5):
        m = lsf(w["x"] - x0)
        F = np.dot(m, w["p"]) / np.dot(m, m)
        c = np.sum((w["p"] - F * m) ** 2)
        if c < best[0]:
            best = (c, x0, F)
    return best[1], best[2]


def residual_rows(wins, model):
    """Per transit: mean residual (fraction of window flux) in XB bins; model(w) -> (x0, residual array)."""
    rows = {}
    for w in wins:
        x0, r = model(w)
        rows.setdefault(w["tid"], []).append((w["theta"], w["x"] - x0, r))
    out = []
    for tid, ws in rows.items():
        th = ws[0][0]
        acc = np.zeros(len(XB) - 1); n = np.zeros(len(XB) - 1)
        for _, u, r in ws:
            k = np.digitize(u, XB) - 1; ok = (k >= 0) & (k < len(XB) - 1) & np.isfinite(r)
            np.add.at(acc, k[ok], r[ok]); np.add.at(n, k[ok], 1)
        out.append((th, np.where(n > 0, acc / np.maximum(n, 1), np.nan)))
    return sorted(out)


def draw_rows(ax, rows, by_angle=True, maxh=6.0):
    """by_angle: each transit at its scan angle, height filling the gaps (<= maxh deg); else one row per transit."""
    th = np.array([t for t, _ in rows])
    if by_angle:
        mid = np.r_[th[0] - maxh / 2, 0.5 * (th[1:] + th[:-1]), th[-1] + maxh / 2]
        lo, hi = np.maximum(mid[:-1], th - maxh / 2), np.minimum(mid[1:], th + maxh / 2)
    else:
        lo, hi = np.arange(len(rows)) - 0.5, np.arange(len(rows)) + 0.5
    # one mesh for all transits (separate images get anti-aliased edges in the PDF); gaps become empty rows
    edges, data = [], []
    for (t, r), a, b in zip(rows, lo, hi):
        if edges and a > edges[-1] + 1e-9:
            data.append(np.full(len(XB) - 1, np.nan)); edges.append(a)
        if not edges:
            edges.append(a)
        data.append(r); edges.append(b)
    ax.pcolormesh(XB, np.array(edges), np.ma.masked_invalid(np.array(data)), cmap="RdBu_r", vmin=-VMAX, vmax=VMAX,
                  shading="flat", edgecolors="none", antialiased=False, rasterized=True)
    ax.set_xlim(XB[0], XB[-1])
    if by_angle:
        ax.set_ylim(0, 360); ax.set_yticks(range(0, 361, 60))
    else:
        ax.set_ylim(-0.5, len(rows) - 0.5)
        k = np.linspace(0, len(rows) - 1, 7).astype(int)
        ax.set_yticks(k); ax.set_yticklabels([f"{th[i]:.0f}°" for i in k])
    ax.set_xlabel("AL offset [mas]"); ax.set_xticks([-500, 0, 500])


def library_model(w):
    lsf = L.get_lsf(LIB, w)
    x0, F = fit_window(w, lsf, L.peak(w["x"], w["p"]))
    return x0, (w["p"] - F * lsf(w["x"] - x0)) / np.nansum(w["p"])


# ------------------------------------------------------------------ Fig. 2: single star
wins = L.read_windows(D / "142367965317026048.csv")
x0s = np.array([L.peak(w["x"], w["p"]) for w in wins]); Fs = np.array([np.nansum(w["p"]) for w in wins])
U = np.concatenate([w["x"] - c for w, c in zip(wins, x0s)]); V = np.concatenate([w["p"] / f for w, f in zip(wins, Fs)])
grid = np.arange(-600, 601, 10.0)
med = np.array([np.nanmedian(V[np.abs(U - g) < 10]) if np.any(np.abs(U - g) < 10) else np.nan for g in grid])
med_f = lambda u: np.interp(u, grid, med)


def median_model(w):
    x0 = L.peak(w["x"], w["p"])
    return x0, w["p"] / np.nansum(w["p"]) - med_f(w["x"] - x0)


rows_med, rows_lib = residual_rows(wins, median_model), residual_rows(wins, library_model)
rms = lambda rows: np.sqrt(np.nanmean(np.concatenate([r[np.abs(0.5 * (XB[1:] + XB[:-1])) < 300] for _, r in rows]) ** 2))
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.45), gridspec_kw=dict(width_ratios=[1.1, 1, 1], wspace=0.42))
ax[0].plot(U, V, ".", ms=1, color="0.55", alpha=0.4, rasterized=True)
ax[0].plot(grid, med, "k-", lw=1.2, label="median of this star")
ax[0].annotate("shoulder", (-170, 0.045), (-470, 0.15), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
ax[0].set_xlim(-600, 600); ax[0].set_xlabel("AL offset [mas]"); ax[0].set_ylabel("sample / window flux")
ax[0].legend(fontsize=6.5, loc="upper right"); ax[0].set_title("(a) all AF2–9 samples", fontsize=7.5)
draw_rows(ax[1], rows_med, by_angle=False); ax[1].set_ylabel("transits, sorted by scan angle")
ax[1].set_title(f"(b) own median, rms {100 * rms(rows_med):.1f} %", fontsize=7.5)
draw_rows(ax[2], rows_lib, by_angle=False); ax[2].set_yticklabels([])
ax[2].set_title(f"(c) library LSF, rms {100 * rms(rows_lib):.1f} %", fontsize=7.5)
sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-VMAX, VMAX))
fig.colorbar(sm, ax=ax[1:], fraction=0.03, pad=0.02, label="residual / window flux")
fig.savefig(OUT / "single_profiles.pdf", dpi=300, bbox_inches="tight")
print("single star: rms median", rms(rows_med), "library", rms(rows_lib), len(wins), "windows")

# ------------------------------------------------------------------ Fig. 3: two resolved pairs
# beta: light fraction of the companion. A single-star fit of a blend centres on the light centre, so the companion
# appears at (1 - beta) w and the target at -beta w; for the wide pair the fit locks on the target (beta -> 0).
pairs = [("142034778935338752", -505.7, -563.4, 0.0, "0.76″ pair, companion 2.3 mag fainter"),
         ("5620442208407597824", -180.4, 16.3, 1 / (1 + 10 ** (-0.4 * 0.51)), "181-mas pair, companion 0.5 mag brighter")]
fig, axs = plt.subplots(1, 4, figsize=(TW, 2.7), gridspec_kw=dict(width_ratios=[1, 0.045, 0.55, 1.1]))
axs[2].axis("off"); ax = [axs[0], axs[3]]; cax = axs[1]
th = np.linspace(0, 360, 721)
# (a) wide pair: residual lobe follows the predicted AL offset of the companion
sid, dra, dde = "142034778935338752", -505.7, -563.4
draw_rows(ax[0], residual_rows(L.read_windows(D / f"{sid}.csv"), library_model))
w = dra * np.sin(np.radians(th)) + dde * np.cos(np.radians(th))
ax[0].plot(w, th, "k-", lw=0.7, alpha=0.8)
ax[0].set_ylabel("scan angle [deg]"); ax[0].set_title("(a) 0.76″ pair: residuals", fontsize=7.5)
fig.colorbar(sm, cax=cax, label="residual / window flux")
# (b) unresolved near-equal pair: excess second moment against scan angle, Delta sigma^2 = w^2 f / (1 + f)^2
sid, dra, dde, dG = "5620442208407597824", -180.4, 16.3, 0.51
f = 10 ** (-0.4 * dG)   # fainter / brighter
per = {}
for wd in L.read_windows(D / f"{sid}.csv"):
    lsf = L.get_lsf(LIB, wd)
    x0, F = fit_window(wd, lsf, L.peak(wd["x"], wd["p"]))
    u = wd["x"] - x0; m = F * lsf(u); k = np.abs(u) < 300
    mom = lambda y: np.sum(u[k] ** 2 * y[k]) / np.sum(y[k])
    per.setdefault(wd["tid"], (wd["theta"], []))[1].append(mom(wd["p"]) - mom(m))
tt = np.array([v[0] for v in per.values()]); ds = np.array([np.median(v[1]) for v in per.values()])
pred = (dra * np.sin(np.radians(th)) + dde * np.cos(np.radians(th))) ** 2 * f / (1 + f) ** 2
scale = np.sum(ds * np.interp(tt, th, pred)) / np.sum(np.interp(tt, th, pred) ** 2)   # moments truncated at +-300 mas
ax[1].plot(tt, ds, "o", ms=3.5, color="C0", label="per transit")
ax[1].plot(th, scale * pred, "k-", lw=1, label=f"$w^2 f/(1+f)^2$, scaled by {scale:.2f}")
ax[1].axhline(0, color="0.6", lw=0.6)
ax[1].set_xlim(0, 360); ax[1].set_xticks(range(0, 361, 60))
ax[1].set_xlabel("scan angle [deg]"); ax[1].set_ylabel("$\\Delta\\sigma^2$ [mas$^2$]")
ax[1].set_title("(b) 181-mas pair: broadening", fontsize=7.5)
print("181-mas pair: moment scale", scale)
fig.savefig(OUT / "geom_076.pdf", dpi=300, bbox_inches="tight")
print("wrote", OUT / "single_profiles.pdf", OUT / "geom_076.pdf")
