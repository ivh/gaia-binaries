"""Figure 1 of the paper: the measurement on one known pair (B 1870, 88 mas) that DR4 lists as a single source.
Panel (b) shows our pair fit; the curve in (c) uses only the ORB6 orbit, the V magnitudes and the LSF library.

    uv run scripts/fig_concept.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
import lsf_v2  # noqa: E402
import orb6  # noqa: E402
from astropy.table import Table  # noqa: E402

D = Path("data/epoch_image"); OUT = Path("paper/figs")
TW = 6.69  # A&A text width [in]: drawn at printed size
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
NAME, SID = "B  1870", "5947703426287548288"
ALONG, ACROSS = "C1", "C0"
NEAR = 20.0              # "along"/"across": scan direction within this angle of the pair or its normal [deg]
YMAX = 2600.0
X0 = np.arange(-80, 80.01, 1.0)
lsf_v2.patch()
LIB = L.cached_lsfs("bright@gvr@all")
orbit = [o for o in orb6.parse("data/orb6orbits.txt") if o["name"] == NAME][0]
beta = 1 / (1 + 10 ** (0.4 * (orbit["v2"] - orbit["v1"])))      # light fraction of the secondary


def position(year):
    el = {k: np.full(np.size(year), orbit[k]) for k in ("P", "T0", "e", "omega", "Node", "i", "a")}
    rho, pa = orb6.rho_theta(el, np.atleast_1d(year))
    return 1e3 * rho, pa


def excess(x, p, lsf):
    """Second moment of the profile minus that of the best single star, within +-300 mas; and the fitted centre."""
    ok = np.isfinite(p); x, p = x[ok], p[ok]
    u = x[:, None] - L.peak(x, p) - X0[None]
    m = lsf(u.ravel()).reshape(u.shape)
    F = (m * p[:, None]).sum(0) / (m * m).sum(0)
    j = ((p[:, None] - F * m) ** 2).sum(0).argmin()
    k = np.abs(u[:, j]) < 300
    mom = lambda y: np.sum(u[k, j] ** 2 * y[k]) / np.sum(y[k])
    return mom(p) - mom(m[:, j]), x[0] - u[0, j]


fit = Table.read(lsf_v2.OUT / "fits/orb6/gvr/lin" / f"{SID}_joint.ecsv")[0]
beta_fit = fit["f"] / (1 + fit["f"])


def fitted_sep(w):
    t = w["year"] - fit["tref"]; th = np.radians(w["theta"])
    return (fit["dra*"] + fit["mu_ra*"] * t) * np.sin(th) + (fit["ddec"] + fit["mu_dec"] * t) * np.cos(th)


def centre(w, lsf, sep):
    """Light centre of the fitted pair in one window."""
    best = (np.inf, 0)
    for x0 in L.peak(w["x"], w["p"]) + np.arange(-60, 60.1, 1.0):
        m = blend(lsf, w["x"] - x0, sep, beta_fit)
        best = min(best, (np.sum((w["p"] - m * (m @ w["p"]) / (m @ m)) ** 2), x0))
    return best[1]


def blend(lsf, u, w, beta=beta):
    return 1e6 * ((1 - beta) * lsf(u + beta * w) + beta * lsf(u - (1 - beta) * w))     # electrons, as L.peak expects


wins = [w for w in L.read_windows(D / "calib" / f"{SID}.csv")]
rho, pa = position(np.array([w["year"] for w in wins]))
per, prof = {}, {"along": [], "across": []}
for w, r, p in zip(wins, rho, pa):
    lsf = L.get_lsf(LIB, w)
    phi = (w["theta"] - p + 90) % 180 - 90                       # scan direction from the pair axis
    ds, x0 = excess(w["x"], w["p"], lsf)
    sep = r * np.cos(np.radians(w["theta"] - p))                 # signed: phi is folded
    u = w["x"] - x0
    dp, _ = excess(w["x"], blend(lsf, u, sep), lsf)
    per.setdefault(w["tid"], []).append((phi, ds, dp, w["gate"]))
    which = "along" if abs(phi) < NEAR else "across" if abs(phi) > 90 - NEAR else None
    if which and w["gate"] < 9:
        sf = fitted_sep(w)
        prof[which].append((w["x"] - centre(w, lsf, sf), w["p"] / np.nansum(w["p"]), lsf, sf))
T = np.array([[np.median([v[i] for v in vs]) for i in range(3)]
              + [1.4826 * np.median(np.abs([v[1] - np.median([q[1] for q in vs]) for v in vs])) / np.sqrt(len(vs)),
                 min(v[3] for v in vs)] for vs in per.values()])
ok = T[:, 4] < 9
print(f"{len(T)} transits; rho {rho.min():.1f}-{rho.max():.1f}, mean {rho.mean():.1f} mas; light fraction {beta:.3f}")
print(f"measured/predicted slope {np.sum(T[ok, 1] * T[ok, 2]) / np.sum(T[ok, 2] ** 2):.3f}, rms difference "
      f"{np.std(T[ok, 1] - T[ok, 2]):.0f} mas^2 (gates < 9); left out: {T[~ok][:, [0, 1, 4]].round(0).tolist()}")
print({k: len(v) for k, v in prof.items()}, "windows in the stacks")

fig, ax = plt.subplots(1, 3, figsize=(TW, 2.35), gridspec_kw=dict(width_ratios=[1, 1.1, 1.25]), layout="constrained")

# (a) on the sky
a = ax[0]
r0, p0 = position(2017.4); p0 = np.radians(p0[0]); r0 = r0[0]
e, n = r0 * np.sin(p0), r0 * np.cos(p0)
a.add_patch(plt.Circle((0, 0), 160, fc="none", ec="0.55", ls="--", lw=0.8))
a.text(0, 166, "DR4 resolves pairs outside", ha="center", va="bottom", fontsize=6, color="0.35")
for ang, c, lab in ((p0, ALONG, "along"), (p0 + np.pi / 2, ACROSS, "across")):
    d = np.array([np.sin(ang), np.cos(ang)]); mid = np.array([e, n]) / 2
    a.annotate("", mid + 108 * d, mid - 108 * d, arrowprops=dict(arrowstyle="<->", color=c, lw=1.4, shrinkA=0, shrinkB=0))
a.plot([0], [0], "o", ms=7, color="k", zorder=3); a.plot([e], [n], "o", ms=6.2, color="k", zorder=3)
a.text(40, 66, "scan along", color=ALONG, fontsize=6.5, ha="center", va="bottom")
a.text(-84, 20, "scan across", color=ACROSS, fontsize=6.5, ha="center", va="bottom")
a.plot([-25, -135], [-196, -196], "k-", lw=1.5, clip_on=False)
a.text(-80, -190, "LSF width", ha="center", va="bottom", fontsize=6)
a.set_xlim(210, -210); a.set_ylim(-210, 210); a.set_aspect("equal")
a.set_xticks([200, 0, -200]); a.set_yticks([-200, 0, 200])
a.set_xlabel("east [mas]"); a.set_ylabel("north [mas]", labelpad=-6)
a.set_title(f"(a) B 1870, {r0:.0f} mas", fontsize=7.5)

# (b) stacked profiles
a = ax[1]
g = np.arange(-300, 301, 4.0)
mean_lsf = np.mean([l(g) for k in prof.values() for _, _, l, _ in k], axis=0)
norm = np.median([np.sum(l(u)) for k in prof.values() for u, _, l, _ in k])
for which, c in (("across", ACROSS), ("along", ALONG)):
    # offsets counted towards the secondary: half of the scans run the other way
    U = np.concatenate([q[0] * np.sign(q[3]) for q in prof[which]]); V = np.concatenate([q[1] for q in prof[which]])
    a.plot(U, V, ".", ms=2.2, color=c, alpha=0.45, mew=0, rasterized=True)
    pred = np.mean([blend(l, g * np.sign(sep), sep, beta_fit) / 1e6 for _, _, l, sep in prof[which]], axis=0) / norm
    a.plot(g, pred, "-", color=c, lw=1.2, label=f"scan {which}")
a.plot(g, mean_lsf / norm, "k--", lw=0.9, label="single star")
a.set_xlim(-250, 250); a.set_ylim(0, None); a.set_xlabel("along-scan offset [mas]"); a.set_ylabel("sample / window flux")
a.legend(loc="upper right", frameon=False, borderaxespad=0.1, handlelength=1.3, fontsize=6)
a.set_title("(b) profiles", fontsize=7.5)

# (c) excess width against scan direction
a = ax[2]
ph = np.linspace(-90, 90, 91)
lsfs = [L.get_lsf(LIB, w) for w in wins[::max(1, len(wins) // 24)]]
xs = np.arange(-529, 530, 58.9)


def curve(r):
    # averaged over LSFs and sub-sample phases, as the transits are
    return np.array([np.median([excess(xs + 58.9 * ((i * 0.382) % 1 - 0.5), blend(l, xs + 58.9 * ((i * 0.382) % 1 - 0.5), r * np.cos(np.radians(q))), l)[0]
                                for i, l in enumerate(lsfs)]) for q in ph])


a.fill_between(ph, curve(rho.min()), curve(rho.max()), color="0.8", lw=0)
a.plot(ph, curve(r0), "k-", lw=0.9)
a.text(46, 1080, "predicted\nfrom orbit", fontsize=6)
col = np.where(np.abs(T[:, 0]) < NEAR, ALONG, np.where(np.abs(T[:, 0]) > 90 - NEAR, ACROSS, "0.35"))
for (p, d, _, s, _), c in zip(T[ok], col[ok]):
    a.errorbar(p, d, s, fmt="o", ms=2.8, color=c, elinewidth=0.6, mew=0)
for p, d, *_ in T[~ok]:
    a.annotate("", (p, YMAX), (p, YMAX - 260), arrowprops=dict(arrowstyle="->", color=ALONG, lw=1))
a.axhline(0, color="0.6", lw=0.6)
a.set_xlim(-90, 90); a.set_xticks(range(-90, 91, 45)); a.set_ylim(-300, YMAX)
a.set_xlabel("scan direction from pair axis [deg]"); a.set_ylabel("excess width $\\Delta\\sigma^2$ [mas$^2$]")
a.set_title(f"(c) all {len(T)} transits", fontsize=7.5)
fig.savefig(OUT / "concept.pdf", dpi=300)
print("wrote", OUT / "concept.pdf")
