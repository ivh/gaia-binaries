"""Figures for paper/gaia_pairs.tex from the result tables (injection grid, nulls, pilot, calibration).

    uv run scripts/paper_figs.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table

D = Path("data/epoch_image")
OUT = Path("paper/figs")
# drawn at printed size (A&A text width 17 cm, column 8.8 cm) so that the fonts stay 7-8 pt in print
TW, CW = 6.69, 3.46
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
# flux ratio is ordered: sequential viridis (colour-blind safe) over its full range, with markers and dark marker
# edges so that the pale yellow end keeps its contrast on white
FCOL = {f: matplotlib.colormaps["viridis"](x) for f, x in zip((0.03, 0.05, 0.1, 0.3, 0.6, 0.9), np.linspace(0.0, 0.97, 6))}
FMRK = {0.03: "v", 0.05: "s", 0.1: "D", 0.3: "o", 0.6: "^", 0.9: "P"}
import sys
sys.path.insert(0, str(Path(__file__).parent))
from ingest import det_threshold  # noqa: E402  (selections/det_threshold.ecsv, per G and fitted f)


def host_g(path):
    return {int(r["source_id"]): float(r["g"]) for r in Table.read(path)}


def rel_det(e, hosts):
    """dchi2/win over the detection threshold for the G of the host and the fitted f (> 1: detected)."""
    g = np.array([hosts[int(h)] for h in e["host"]])
    return np.asarray(e["det"], float) / det_threshold(g, np.asarray(e["f"], float))


def det_of(path, g_of):
    """dchi2/win over threshold for a directory of fits; g_of: source_id -> G."""
    rows = [(int(f.name.split("_")[0]), Table.read(f)[0]) for f in sorted(Path(path).glob("*_joint.ecsv"))]
    det = np.array([(r["chi2_single"] - r["chi2"]) / r["n_win"] for _, r in rows])
    thr = det_threshold(np.array([g_of[s] for s, _ in rows]), np.array([float(r["f"]) for _, r in rows]))
    return det / thr


# ---------------------------------------------------------------- 1. injection grid
e = Table.read(D / "inject_grid_v4" / "eval.ecsv")
e["rel"] = rel_det(e, host_g("selections/inject_hosts.ecsv"))
inj, nul = e[e["rho_t"] > 0], e[e["rho_t"] == 0]
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.35))
rhos = np.array(sorted(set(np.round(inj["rho_t"]))))
for f, c in FCOL.items():
    m = np.isclose(inj["f_t"], f)
    ok = inj["rel"] > 1
    frac = [np.mean(ok[m & (np.round(inj["rho_t"]) == r)]) for r in rhos]
    ax[0].plot(rhos, frac, "-", marker=FMRK[f], ms=4.5, color=c, mec="0.15", mew=0.5, label=f"f = {f}")
    jit = 1 + 0.03 * (list(FCOL).index(f) - 2.5)
    ax[1].plot(inj["rho_t"][m] * jit, np.clip(inj["rel"][m], 0.003, None), FMRK[f], ms=3.5, color=c, mec="0.15", mew=0.4, label=f"f = {f}")
    d = m & ok
    ax[2].plot(inj["rho_t"][d] * jit, inj["rho"][d], FMRK[f], ms=3.5, color=c, mec="0.15", mew=0.4)
ax[0].set_xlabel("injected $\\rho$ [mas]"); ax[0].set_ylabel("detected fraction")
ax[0].set_ylim(-0.05, 1.05); ax[0].legend(loc="lower right")
ax[1].set_yscale("log")
ax[1].axhline(1, color="k", lw=1, ls="--", label="threshold")
nss_g = host_g("selections/nss_nulls.ecsv")
nss_lin = det_of(D / "nssnull_v4_lin", nss_g)
ax[1].axhspan(0.003, max(nss_lin.max(), nul["rel"].max()), color="0.85", zorder=0, label="null range")
ax[1].plot(np.full(len(nul), 15), np.clip(nul["rel"], 0.003, None), "kx", ms=4, label="hosts, no injection")
ax[1].set_xlabel("injected $\\rho$ [mas]"); ax[1].set_ylabel("$\\Delta\\chi^2/N_{win}$ / threshold")
h, l = ax[1].get_legend_handles_labels()  # flux-ratio colours are in the left panel
keep = [i for i, t in enumerate(l) if not t.startswith("f = ")]
ax[1].legend([h[i] for i in keep], [l[i] for i in keep], loc="lower right", fontsize=6.5)
lim = [0, 200]
ax[2].plot(lim, lim, "k:", lw=0.8)
ax[2].set_xlabel("injected $\\rho$ [mas]"); ax[2].set_ylabel("recovered $\\rho$ [mas] (detections)")
for a in ax:
    a.set_xticks(rhos); a.set_xticklabels([f"{r:.0f}" if r != 25 else "" for r in rhos])
fig.tight_layout(); fig.savefig(OUT / "inject_grid.pdf", dpi=300)

# ---------------------------------------------------------------- 2. detection statistics by class
pil = Table.read(D / "pilot_v4_chosen" / "pilot_summary.ecsv")
import pandas as pd  # noqa: E402
pil_rel = np.asarray(pil["dchi2_per_win"], float) / det_threshold(np.asarray(pil["g"], float), np.asarray(pil["f"], float))
cat = pd.read_parquet("data/catalogue/fullrun.parquet")
ins = cat[(cat["status"] == "ok") & cat["nss_type"].isin(["Orbital", "AstroSpectroSB1"]) & (cat["nss_rmax"] < 10)
          & ~cat["flag"].astype(bool)]
ins_rel = (ins["dchi2_win"] / ins["thr_det"]).to_numpy(float)
ins_bright = ins["g"].to_numpy(float) < 11
groups = [("RUWE $\\approx$ 1\nnulls", pil_rel[pil["kind"] == "null"]),
          ("injection hosts\n(no injection)", nul["rel"]),
          ("NSS nulls\nlinear", nss_lin),
          ("NSS nulls\nquadratic", det_of(D / "nssnull_v4_quad", nss_g)),
          (f"in-sample\nnulls, G<11\n({ins_bright.sum()})", ins_rel[ins_bright]),
          (f"in-sample\nnulls, G$\\geq$11\n({(~ins_bright).sum()})", ins_rel[~ins_bright]),
          ("pilot\ncandidates", pil_rel[pil["kind"] == "new"]),
          ("WDS controls\n($\\rho\\lesssim$0.2\")", pil_rel[pil["kind"] == "wds_close"])]
fig, ax = plt.subplots(figsize=(TW, 2.7))
rng = np.random.default_rng(1)
for k, (lab, v) in enumerate(groups):
    v = np.clip(np.asarray(v, float), 0.003, None)
    if len(v) > 100:  # in-sample nulls: median, 99.5th percentile, maximum
        q = np.percentile(v, [50, 99.5, 100])
        ax.plot([k] * 3, q, "_", ms=18, mew=2, color="0.4")
        ax.vlines(k, q[0], q[2], color="0.4", lw=1)
        continue
    ax.plot(k + rng.uniform(-0.18, 0.18, len(v)), v, "o", ms=4, alpha=0.8,
            color="0.4" if k < 6 else ("C3" if k == 6 else "C0"))
ax.set_yscale("log"); ax.axhline(1, color="k", ls="--", lw=1)
ax.text(len(groups) - 0.55, 1.15, "threshold", ha="right", fontsize=7.5)
ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5)
ax.set_ylabel("$\\Delta\\chi^2/N_{win}$ / threshold")
fig.tight_layout(); fig.savefig(OUT / "detection_classes.pdf", dpi=300)

# ---------------------------------------------------------------- 3. calibration with errors
s = Table.read(D / "calib_v4_chosen" / "calib_summary.ecsv")
b = Table.read(D / "calib_v4_chosen" / "boot_summary.ecsv")
eb = {" ".join(n.split()): float(x) for n, x in zip(b["name"], b["e_boot"])}
SYS = 1.9
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.5))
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
fig.tight_layout(); fig.savefig(OUT / "calib_errors.pdf", dpi=300)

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
ef["rel"] = rel_det(ef, host_g("selections/faint_hosts.ecsv"))
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.5))
for f in (0.1, 0.3, 0.6):
    c = FCOL[f]
    for tab, ls, lab in ((e, "--", "G 7.5–11"), (ef, "-", "G 11–13")):   # as Fig. inject: colour and marker by f
        t_ = tab[tab["rho_t"] > 0]
        ok = t_["rel"] > 1
        m = np.isclose(t_["f_t"], f)
        frac = [np.mean(ok[m & (np.round(t_["rho_t"]) == r)]) for r in rhos]
        ax[0].plot(rhos, frac, ls, marker=FMRK[f], ms=4.5, color=c, mec="0.15", mew=0.5,
                   mfc="white" if ls == "--" else c, label=f"f = {f}, {lab}")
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
ax[1].set_xlabel("ORB6 period [yr]"); ax[1].set_ylabel("$\\Delta\\rho/\\rho$ [%]"); ax[1].legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "faint_validation.pdf", dpi=300)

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
fig, ax = plt.subplots(figsize=(CW, 2.6))
ax.fill_between(mid, p10, p90, color="0.85", label="single stars, 10–90 %")
ax.plot(mid, med, "k-", lw=1.2, label="single stars, median")
for cls, col, lab in (("nss_null", "0.35", "NSS-orbit nulls"), ("detected", "C3", "image detections")):
    m = np.asarray(hc["cls"]) == cls
    ax.plot(np.abs(hc["ecl_lat"][m]), hc["hamp"][m], "o", ms=4, color=col, label=lab)
ax.set_yscale("log"); ax.set_xlim(0, 90)
ax.set_xlabel("|ecliptic latitude| [deg]"); ax.set_ylabel("IPD harmonic amplitude $A_\\mathrm{h}$")
ax.legend(fontsize=5.5, loc="lower left", framealpha=0.85)
fig.tight_layout(); fig.savefig(OUT / "hamp_beta.pdf", dpi=300)
# ---------------------------------------------------------------- 6. DR4 NSS photocentre orbits (P 2-6 yr)
ns = Table.read(D / "nss_orbit_test" / "summary.ecsv").to_pandas()
gd = ns[ns["good"]]
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.35))
ax[0].scatter(gd["f"], gd["q"], s=8, c="C0", alpha=0.7, lw=0)
ff = np.linspace(0.02, 1, 100)
ax[0].plot(ff, ff ** (1 / 4.5), "k--", lw=1, label="main sequence, $q \\approx f^{1/4.5}$")
ax[0].set_xlabel("flux ratio $f$ (images)"); ax[0].set_ylabel("mass ratio $q$ (images + NSS orbit)")
ax[0].set_xlim(0, 1.02); ax[0].set_ylim(0, 1.6); ax[0].legend(fontsize=7, loc="upper left")
ok = np.isfinite(gd["M_ms"])
ax[1].scatter(gd["M_ms"][ok], gd["M_dyn"][ok], s=8, c="C0", alpha=0.7, lw=0)
lim = [0.4, 8]
ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
for a_ in (ax[1].xaxis, ax[1].yaxis):
    a_.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8])); a_.set_minor_locator(NullLocator()); a_.set_major_formatter(ScalarFormatter())
ax[1].set_xlabel("$M_\\mathrm{MS}$ [M$_\\odot$] (from $M_G$, $q$)"); ax[1].set_ylabel("$M_\\mathrm{dyn}$ [M$_\\odot$]")
ax[2].scatter(gd["P_nss"], gd["P_free"], s=8, c=np.where(gd["ti_corr"].abs() > 0.9, "C0", "C3"), alpha=0.7, lw=0)
ax[2].plot([1.5, 7], [1.5, 7], "k--", lw=1)
ax[2].set_xlim(1.5, 6.5); ax[2].set_ylim(0, 12)
ax[2].set_xlabel("$P$ of the NSS orbit [yr]"); ax[2].set_ylabel("$P$ of the free Keplerian fit [yr]")
ax[2].plot([], [], "o", ms=4, color="C0", label="orbit shape as NSS ($|r| > 0.9$)")
ax[2].plot([], [], "o", ms=4, color="C3", label="different shape"); ax[2].legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "nss_orbits.pdf", dpi=300)

# ---------------------------------------------------------------- 7. DR4 resolved pairs
rc = Table.read(D / "resolved_calib" / "compare.ecsv").to_pandas()
rc = rc[~rc["flipped"]]
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.35))
col = np.where(rc["g"] < 11, "C0", "C1")
ax[0].scatter(rc["dg"], 100 * rc["drho_rel"], s=12, c=col); ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_xlabel("$\\Delta G$ (Gaia DR4)"); ax[0].set_ylabel("$\\Delta\\rho/\\rho$ [%]")
ax[1].scatter(rc["dg"], rc["dpa"], s=12, c=col); ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("$\\Delta G$ (Gaia DR4)"); ax[1].set_ylabel("$\\Delta$PA [deg]")
ax[2].scatter(rc["dg"], rc["dg_fit"], s=12, c=col); ax[2].plot([0, 3.2], [0, 3.2], "k--", lw=1)
ax[2].set_xlabel("$\\Delta G$ (Gaia DR4)"); ax[2].set_ylabel("$\\Delta G = -2.5 \\log f$ (images)")
ax[0].plot([], [], "o", color="C0", label="$G < 11$"); ax[0].plot([], [], "o", color="C1", label="$G \\geq 11$")
ax[0].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "resolved_calib.pdf", dpi=300)

# ---------------------------------------------------------------- 8. detection threshold against G, false alarms against A_h
cn = pd.read_parquet("data/catalogue/fullrun.parquet")
nl = cn[(cn["status"] == "ok") & cn["nss_type"].isin(["Orbital", "AstroSpectroSB1"]) & (cn["nss_rmax"] < 10)
        & ~cn["flag"].astype(bool) & ~cn["warn"].fillna("").str.contains("red|lpv") & cn["dchi2_win"].notna()]
fig, ax = plt.subplots(1, 2, figsize=(0.8 * TW, 2.4))
gb = np.arange(6.0, 13.01, 0.5)
for regime, sel, c, lab in (("bright_companion", nl["f"] >= 0.1, "C0", "fitted $f \\geq 0.1$"),
                            ("faint_companion", nl["f"] < 0.1, "C1", "fitted $f < 0.1$")):
    x = nl[sel]
    gc, qs = [], []
    for lo, hi in zip(gb[:-1], gb[1:]):
        v = x["dchi2_win"][(x["g"] >= lo) & (x["g"] < hi)].to_numpy(float)
        if len(v) >= 30:
            gc.append((lo + hi) / 2); qs.append(np.percentile(v, [50, 90, 99.5]))
    qs = np.array(qs)
    ax[0].plot(gc, qs[:, 2], "-", color=c, lw=1.5, label=f"99.5 %, {lab}")
    ax[0].plot(gc, qs[:, 1], "--", color=c, lw=1, label="90 %" if regime == "bright_companion" else None)
    for r_ in Table.read("selections/det_threshold.ecsv"):
        if r_["regime"] == regime:
            ax[0].plot([max(r_["g0"], 6.0), min(r_["g1"], 13.0)], [r_["thr"]] * 2, color=c, lw=3, alpha=0.4)
ax[0].set_yscale("log"); ax[0].set_xlabel("$G$"); ax[0].set_ylabel("$\\Delta\\chi^2/N_{win}$ of the in-sample nulls")
ax[0].legend(fontsize=5.5, loc="lower left", framealpha=0.85)
hb = [1, 1.2, 1.5, 2, 3, 5, 100]
hr = nl["hamp_rel"].to_numpy(float); det = nl["detected"].to_numpy(bool)
cen, frac, err = [], [], []
for lo, hi in zip(hb[:-1], hb[1:]):
    m = (hr >= lo) & (hr < hi)
    if m.sum():
        cen.append(np.sqrt(lo * min(hi, 10))); frac.append(100 * det[m].mean()); err.append(100 * np.sqrt(det[m].mean() * (1 - det[m].mean()) / m.sum()))
ax[1].errorbar(cen, frac, yerr=err, fmt="o-", color="C0", capsize=2, label="in-sample nulls")
tg = cn[cn["status"] == "ok"]["hamp_rel"].to_numpy(float)
ax2 = ax[1].twinx(); ax2.hist(tg[np.isfinite(tg)], bins=np.geomspace(1, 30, 30), color="0.8", zorder=0)
ax2.set_yticks([]); ax[1].set_zorder(ax2.get_zorder() + 1); ax[1].patch.set_visible(False)
ax[1].set_xscale("log"); ax[1].set_xlabel("$A_\\mathrm{h}$ / selection cut"); ax[1].set_ylabel("detected [%]")
ax[1].legend(fontsize=7, loc="upper left"); ax[1].text(0.98, 0.95, "grey: targets", transform=ax[1].transAxes, ha="right", va="top", fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "thresholds.pdf", dpi=300)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
