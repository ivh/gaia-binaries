"""Figures for paper/gaia_pairs.tex from the result tables (injection grid, nulls, pilot, calibration).

    uv run scripts/paper_figs.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

D = Path("data/epoch_image")
OUT = Path("paper/figs")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5})
FCOL = {0.03: "#a6761d", 0.05: "#66a61e", 0.1: "#1b9e77", 0.3: "#d95f02", 0.6: "#7570b3", 0.9: "#e7298a"}
THR, THR_FAINT = 3.0, 5.0  # detection: dchi2/win > 3, or > 5 if the fitted f < 0.1


def detected(det, f):
    return ((det > THR) & (f >= 0.1)) | ((det > THR_FAINT) & (f < 0.1))


def det_of(path):
    rows = [Table.read(f)[0] for f in sorted(Path(path).glob("*_joint.ecsv"))]
    return np.array([(r["chi2_single"] - r["chi2"]) / r["n_win"] for r in rows]), np.array([r["rho"] for r in rows])


# ---------------------------------------------------------------- 1. injection grid
e = Table.read(D / "inject_grid_v4" / "eval.ecsv")
inj, nul = e[e["rho_t"] > 0], e[e["rho_t"] == 0]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
rhos = np.array(sorted(set(np.round(inj["rho_t"]))))
for f, c in FCOL.items():
    m = np.isclose(inj["f_t"], f)
    ok = detected(inj["det"], inj["f"])
    frac = [np.mean(ok[m & (np.round(inj["rho_t"]) == r)]) for r in rhos]
    ax[0].plot(rhos, frac, "o-", color=c, label=f"f = {f}")
    jit = 1 + 0.03 * (list(FCOL).index(f) - 2.5)
    ax[1].plot(inj["rho_t"][m] * jit, np.clip(inj["det"][m], 0.03, None), "o", ms=3.5, color=c, label=f"f = {f}")
    d = m & ok
    ax[2].plot(inj["rho_t"][d] * jit, inj["rho"][d], "o", ms=3.5, color=c)
ax[0].set_xlabel("injected $\\rho$ [mas]"); ax[0].set_ylabel("detected fraction")
ax[0].set_ylim(-0.05, 1.05); ax[0].legend(loc="lower right")
ax[1].set_yscale("log")
ax[1].axhline(THR, color="k", lw=1, ls="--", label="threshold")
ax[1].axhline(THR_FAINT, color="k", lw=1, ls=":", label="threshold, $f<0.1$")
nss_lin, _ = det_of(D / "nssnull_v4_lin")
ax[1].axhspan(0.03, max(nss_lin.max(), nul["det"].max()), color="0.85", zorder=0, label="null range")
ax[1].plot(np.full(len(nul), 15), np.clip(nul["det"], 0.03, None), "kx", ms=4, label="hosts, no injection")
ax[1].set_xlabel("injected $\\rho$ [mas]"); ax[1].set_ylabel("$\\Delta\\chi^2/N_{win}$ (single $-$ pair)")
ax[1].legend(loc="upper left", ncol=2, fontsize=6.5)
lim = [0, 200]
ax[2].plot(lim, lim, "k:", lw=0.8)
ax[2].set_xlabel("injected $\\rho$ [mas]"); ax[2].set_ylabel("recovered $\\rho$ [mas] (detections)")
for a in ax:
    a.set_xticks(rhos)
fig.tight_layout(); fig.savefig(OUT / "inject_grid.png", dpi=150)

# ---------------------------------------------------------------- 2. detection statistics by class
pil = Table.read(D / "pilot_v4_chosen" / "pilot_summary.ecsv")
groups = [("RUWE $\\approx$ 1\nnulls", pil["dchi2_per_win"][pil["kind"] == "null"]),
          ("injection hosts\n(no injection)", nul["det"]),
          ("NSS nulls\nlinear", nss_lin),
          ("NSS nulls\nquadratic", det_of(D / "nssnull_v4_quad")[0]),
          ("pilot\ncandidates", pil["dchi2_per_win"][pil["kind"] == "new"]),
          ("WDS controls\n($\\rho\\lesssim$0.2\")", pil["dchi2_per_win"][pil["kind"] == "wds_close"])]
fig, ax = plt.subplots(figsize=(6.8, 3.4))
rng = np.random.default_rng(1)
for k, (lab, v) in enumerate(groups):
    v = np.clip(np.asarray(v, float), 0.03, None)
    ax.plot(k + rng.uniform(-0.18, 0.18, len(v)), v, "o", ms=4, alpha=0.8,
            color="0.4" if k < 4 else ("C3" if k == 4 else "C0"))
ax.set_yscale("log"); ax.axhline(THR, color="k", ls="--", lw=1); ax.axhline(THR_FAINT, color="k", ls=":", lw=1)
ax.text(5.45, THR * 1.15, "threshold", ha="right", fontsize=7.5)
ax.text(5.45, THR_FAINT * 1.15, "threshold, $f<0.1$", ha="right", fontsize=7.5)
ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=7.5)
ax.set_ylabel("$\\Delta\\chi^2/N_{win}$ (single $-$ pair)")
fig.tight_layout(); fig.savefig(OUT / "detection_classes.png", dpi=150)

# ---------------------------------------------------------------- 3. calibration with errors
s = Table.read(D / "calib_v4_chosen" / "calib_summary.ecsv")
b = Table.read(D / "calib_v4_chosen" / "boot_summary.ecsv")
eb = {" ".join(n.split()): float(x) for n, x in zip(b["name"], b["e_boot"])}
SYS = 1.9
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
YMAX = 13
for r in s:
    n = " ".join(r["name"].split())
    err = np.hypot(eb.get(n, np.nan), SYS * np.sqrt(2))  # 2-D: bootstrap + SYS mas/axis floor
    out = n == "HU 1320"
    col = "C3" if out else "C0"
    if out:
        ax[0].annotate(f"{' '.join(n.split())}\n{r['dpos']:.0f} mas", (r["rho_orb"], YMAX - 0.3), xytext=(r["rho_orb"], YMAX - 3.5),
                       fontsize=6.5, color=col, ha="center", arrowprops=dict(arrowstyle="->", color=col))
    else:
        ax[0].errorbar(r["rho_orb"], r["dpos"], yerr=err, fmt="o", ms=4, color=col, capsize=2)
        ax[0].annotate(n, (r["rho_orb"], r["dpos"]), fontsize=5.5, xytext=(3, -8) if n == "A 2700" else (3, 3),
                       textcoords="offset points")
    ax[1].plot(r["rho_orb"], r["drho_rel"] * 100, "o", ms=4, color=col)
ax[0].set_ylim(0, YMAX); ax[0].set_xlabel("ORB6 $\\rho$ [mas]"); ax[0].set_ylabel("|position $-$ ORB6| [mas]")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("ORB6 $\\rho$ [mas]"); ax[1].set_ylabel("$\\Delta\\rho/\\rho$ [%]")
ax[1].set_ylim(-25, 10)
fig.tight_layout(); fig.savefig(OUT / "calib_errors.png", dpi=150)

# ---------------------------------------------------------------- 4. validation at G = 11-13
def orb6_offsets(lin_dir, quad_dir, periods):
    out = []
    for fl in sorted(Path(lin_dir).glob("*_joint.ecsv")):
        L, Q = Table.read(fl)[0], Table.read(Path(quad_dir) / fl.name)[0]
        r = Q if (L["chi2"] - Q["chi2"]) / L["n_win"] > 0.5 else L
        fit = np.array([r["dra*"], r["ddec"]]); o = np.array([r["orb_dra"], r["orb_ddec"]])
        if np.hypot(*(fit + o)) < np.hypot(*(fit - o)):
            o = -o
        ro = np.hypot(*o)
        out.append((periods[int(fl.name.split("_")[0])], (r["rho"] - ro) / ro, r["chi2_orb6track"] < r["chi2"],
                    " ".join(r["orb6"].split())))
    return out


ef = Table.read(D / "faint_inject_v4" / "eval.ecsv")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for f in (0.1, 0.3, 0.6):
    c = FCOL[f]
    for tab, ls, mk, lab in ((e, "--", "o", "G 7.5–11"), (ef, "-", "s", "G 11–13")):
        t_ = tab[tab["rho_t"] > 0]
        ok = detected(t_["det"], t_["f"])
        m = np.isclose(t_["f_t"], f)
        frac = [np.mean(ok[m & (np.round(t_["rho_t"]) == r)]) for r in rhos]
        ax[0].plot(rhos, frac, ls, marker=mk, ms=4, color=c, mfc="white" if ls == "--" else c,
                   label=f"f = {f}, {lab}")
ax[0].set_xticks(rhos); ax[0].set_ylim(-0.05, 1.05)
ax[0].set_xlabel("injected $\\rho$ [mas]"); ax[0].set_ylabel("detected fraction"); ax[0].legend(fontsize=6.5, ncol=2, loc="lower right")
cm = Table.read("data/calib_targets.ecsv"); fm = Table.read("data/faint_orb6.ecsv")
bright = orb6_offsets(D / "calib_v4_lin", D / "calib_v4_quad", {int(a): float(b) for a, b in zip(cm["source_id"], cm["P"])})
red = orb6_offsets(D / "faint_orb6_v4_lin", D / "faint_orb6_v4_quad", {int(a): float(b) for a, b in zip(fm["source_id"], fm["P"])})
for rows, col, lab in ((bright, "C0", "ORB6 calibration ($G$ 6–9.4)"), (red, "C3", "red ORB6 pairs ($G$ 9–12.2)")):
    for k, (P, d, trk, n) in enumerate(rows):
        if n == "HU 1320":
            continue
        ax[1].plot(P, 100 * d, "o", ms=5, color=col, mfc=col if trk else "white", label=lab if k == 0 else None)
ax[1].plot([], [], "o", color="0.5", mfc="0.5", label="ORB6 track fits better than our model")
ax[1].plot([], [], "o", color="0.5", mfc="white", label="our model fits better")
ax[1].set_xscale("log"); ax[1].axhline(0, color="k", lw=0.6); ax[1].axvline(20, color="0.6", ls=":", lw=1)
ax[1].set_xticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
ax[1].set_xlabel("ORB6 period [yr]"); ax[1].set_ylabel("$\\Delta\\rho/\\rho$ [%]"); ax[1].legend(fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "faint_validation.png", dpi=150)

# ---------------------------------------------------------------- 5. IPD harmonic amplitude vs ecliptic latitude
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.table import join
smp = join(Table.read("data/sample_g13_1e-3.ecsv"), Table.read("data/sample_g13_1e-3.astro.ecsv"), keys="source_id")
beta = np.abs(SkyCoord(np.asarray(smp["ra"]) * u.deg, np.asarray(smp["dec"]) * u.deg).barycentrictrueecliptic.lat.deg)
single = np.ma.filled(smp["ruwe_as"], 9) < 1.2
h = np.ma.filled(smp["hamp_as"], np.nan)
edges = np.arange(0, 91, 10); mid = 0.5 * (edges[1:] + edges[:-1])
med = [np.nanmedian(h[single & (beta >= a) & (beta < b)]) for a, b in zip(edges[:-1], edges[1:])]
p10 = [np.nanpercentile(h[single & (beta >= a) & (beta < b)], 10) for a, b in zip(edges[:-1], edges[1:])]
p90 = [np.nanpercentile(h[single & (beta >= a) & (beta < b)], 90) for a, b in zip(edges[:-1], edges[1:])]
hc = Table.read("data/hamp_check.ecsv")
fig, ax = plt.subplots(figsize=(4.4, 3.2))
ax.fill_between(mid, p10, p90, color="0.85", label="single stars, 10–90 %")
ax.plot(mid, med, "k-", lw=1.2, label="single stars, median")
for cls, col, lab in (("nss_null", "0.35", "NSS-orbit nulls"), ("detected", "C3", "image detections")):
    m = np.asarray(hc["cls"]) == cls
    ax.plot(np.abs(hc["ecl_lat"][m]), hc["hamp"][m], "o", ms=4, color=col, label=lab)
ax.set_yscale("log"); ax.set_xlim(0, 90)
ax.set_xlabel("|ecliptic latitude| [deg]"); ax.set_ylabel("IPD harmonic amplitude $A_\\mathrm{h}$")
ax.legend(fontsize=6.5, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "hamp_beta.png", dpi=150)
print("wrote", [p.name for p in OUT.glob("*.png")])
