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
import qvalue  # noqa: E402
from ingest import Q_DET, Q_MAP  # noqa: E402

QM = qvalue.load(Q_MAP)
QMIN = 1e-4  # plotting floor


def host_g(path):
    return {int(r["source_id"]): float(r["g"]) for r in Table.read(path)}


def q_inj(e, hosts):
    """q-value of injection fits (host G, fitted rho and f, dchi2/win); detected if < Q_DET."""
    g = np.array([hosts[int(h)] for h in e["host"]])
    return qvalue.qvalues(QM, g, e["rho"], e["f"], e["det"])


def q_dir(path, g_of):
    """q-value for a directory of fits; g_of: source_id -> G."""
    rows = [(int(f.name.split("_")[0]), Table.read(f)[0]) for f in sorted(Path(path).glob("*_joint.ecsv"))]
    det = np.array([(r["chi2_single"] - r["chi2"]) / r["n_win"] for _, r in rows])
    return qvalue.qvalues(QM, [g_of[s] for s, _ in rows], [r["rho"] for _, r in rows], [r["f"] for _, r in rows], det)


def q_axis(a, label=True):
    a.set_yscale("log"); a.invert_yaxis()
    a.axhline(Q_DET, color="k", lw=1, ls="--", label=f"q = {Q_DET}" if label else None)


# ---------------------------------------------------------------- 1. injection grid
e = Table.read(D / "inject_grid_v7" / "eval.ecsv")
e["q"] = q_inj(e, host_g("selections/inject_hosts.ecsv"))
inj, nul = e[e["rho_t"] > 0], e[e["rho_t"] == 0]
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.35))
rhos = np.array(sorted(set(np.round(inj["rho_t"]))))
for f, c in FCOL.items():
    m = np.isclose(inj["f_t"], f)
    ok = inj["q"] < Q_DET
    frac = [np.mean(ok[m & (np.round(inj["rho_t"]) == r)]) for r in rhos]
    ax[0].plot(rhos, frac, "-", marker=FMRK[f], ms=4.5, color=c, mec="0.15", mew=0.5, label=f"f = {f}")
    jit = 1 + 0.03 * (list(FCOL).index(f) - 2.5)
    ax[1].plot(inj["rho_t"][m] * jit, np.clip(inj["q"][m], QMIN, None), FMRK[f], ms=3.5, color=c, mec="0.15", mew=0.4, label=f"f = {f}")
    d = m & ok
    ax[2].plot(inj["rho_t"][d] * jit, inj["rho"][d], FMRK[f], ms=3.5, color=c, mec="0.15", mew=0.4)
ax[0].set_xlabel("injected $\\rho$ [mas]"); ax[0].set_ylabel("detected fraction")
ax[0].set_ylim(-0.05, 1.05); ax[0].legend(loc="lower right")
q_axis(ax[1])
nss_g = host_g("selections/nss_nulls.ecsv")
nss_lin = q_dir(D / "nssnull_v7_lin", nss_g)
ax[1].axhspan(1, max(min(nss_lin.min(), nul["q"].min()), QMIN), color="0.85", zorder=0, label="null range")
ax[1].plot(np.full(len(nul), 15), np.clip(nul["q"], QMIN, None), "kx", ms=4, label="hosts, no injection")
ax[1].set_xlabel("injected $\\rho$ [mas]"); ax[1].set_ylabel("q-value")
h, l = ax[1].get_legend_handles_labels()  # flux-ratio colours are in the left panel
keep = [i for i, t in enumerate(l) if not t.startswith("f = ")]
ax[1].legend([h[i] for i in keep], [l[i] for i in keep], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.5,
             frameon=False, handlelength=1.2, columnspacing=0.8)
lim = [0, 200]
ax[2].plot(lim, lim, "k:", lw=0.8)
ax[2].set_xlabel("injected $\\rho$ [mas]"); ax[2].set_ylabel("recovered $\\rho$ [mas] (detections)")
for a in ax:
    a.set_xticks(rhos); a.set_xticklabels([f"{r:.0f}" if r != 25 else "" for r in rhos])
fig.tight_layout(); fig.savefig(OUT / "inject_grid.pdf", dpi=300)

# ---------------------------------------------------------------- 2. detection statistics by class
pil = Table.read(D / "pilot_v7_chosen" / "pilot_summary.ecsv")
import pandas as pd  # noqa: E402
pil_q = qvalue.qvalues(QM, pil["g"], pil["rho"], pil["f"], pil["dchi2_per_win"])
cat = pd.read_parquet("data/catalogue/fullrun.parquet")
ins = cat[(cat["status"] == "ok") & cat["nss_type"].isin(["Orbital", "AstroSpectroSB1"]) & (cat["nss_rmax"] < 10)
          & ~cat["flag"].astype(bool)]
ins_q = ins["q"].to_numpy(float)
ins_bright = ins["g"].to_numpy(float) < 11
groups = [("RUWE $\\approx$ 1\nnulls", pil_q[pil["kind"] == "null"]),
          ("injection hosts\n(no injection)", nul["q"]),
          ("NSS nulls\nlinear", nss_lin),
          ("NSS nulls\nquadratic", q_dir(D / "nssnull_v7_quad", nss_g)),
          (f"in-sample\nnulls, G<11\n({ins_bright.sum()})", ins_q[ins_bright]),
          (f"in-sample\nnulls, G$\\geq$11\n({(~ins_bright).sum()})", ins_q[~ins_bright]),
          ("pilot\ncandidates", pil_q[pil["kind"] == "new"]),
          ("WDS controls\n($\\rho\\lesssim$0.2\")", pil_q[pil["kind"] == "wds_close"])]
fig, ax = plt.subplots(figsize=(TW, 2.7))
rng = np.random.default_rng(1)
for k, (lab, v) in enumerate(groups):
    v = np.clip(np.asarray(v, float), QMIN, None)
    if len(v) > 100:  # in-sample nulls: median, 0.5th percentile, minimum
        q = np.percentile(v, [50, 0.5, 0])
        ax.plot([k] * 3, q, "_", ms=18, mew=2, color="0.4")
        ax.vlines(k, q[0], q[2], color="0.4", lw=1)
        continue
    ax.plot(k + rng.uniform(-0.18, 0.18, len(v)), v, "o", ms=4, alpha=0.8,
            color="0.4" if k < 6 else ("C3" if k == 6 else "C0"))
q_axis(ax, label=False)
ax.text(len(groups) - 0.55, Q_DET * 0.8, f"q = {Q_DET}", ha="right", fontsize=7.5)
ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=6.5)
ax.set_ylabel("q-value (detections up)")
fig.tight_layout(); fig.savefig(OUT / "detection_classes.pdf", dpi=300)

# ---------------------------------------------------------------- 3. calibration with errors
s = Table.read(D / "calib_v7_chosen" / "calib_summary.ecsv")
b = Table.read(D / "calib_v7_chosen" / "boot_summary.ecsv")
eb = {" ".join(n.split()): float(x) for n, x in zip(b["name"], b["e_boot"])}
SYS = 1.3  # mas per axis (boot_summary.py on calib_v7)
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


ef = Table.read(D / "faint_inject_v7" / "eval.ecsv")
ef["q"] = q_inj(ef, host_g("selections/faint_hosts.ecsv"))
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.5))
for f in (0.1, 0.3, 0.6):
    c = FCOL[f]
    for tab, ls, lab in ((e, "--", "G 7.5–11"), (ef, "-", "G 11–13")):   # as Fig. inject: colour and marker by f
        t_ = tab[tab["rho_t"] > 0]
        ok = t_["q"] < Q_DET
        m = np.isclose(t_["f_t"], f)
        frac = [np.mean(ok[m & (np.round(t_["rho_t"]) == r)]) for r in rhos]
        ax[0].plot(rhos, frac, ls, marker=FMRK[f], ms=4.5, color=c, mec="0.15", mew=0.5,
                   mfc="white" if ls == "--" else c, label=f"f = {f}, {lab}")
ax[0].set_xticks(rhos); ax[0].set_ylim(-0.05, 1.05)
ax[0].set_xlabel("injected $\\rho$ [mas]"); ax[0].set_ylabel("detected fraction"); ax[0].legend(fontsize=6.5, ncol=2, loc="lower right")
cm = Table.read("data/calib_targets.ecsv"); fm = Table.read("data/faint_orb6.ecsv")
bright = orb6_offsets(D / "calib_v7_lin", D / "calib_v7_quad", {int(a): float(b) for a, b in zip(cm["source_id"], cm["P"])})
red = orb6_offsets(D / "faint_orb6_v7_lin", D / "faint_orb6_v7_quad", {int(a): float(b) for a, b in zip(fm["source_id"], fm["P"])})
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

# ---------------------------------------------------------------- 8. where nulls land, the dchi2 needed for detection, false alarms against A_h
from matplotlib.colors import LogNorm  # noqa: E402
cn = pd.read_parquet("data/catalogue/fullrun.parquet")
okc = (cn["status"] == "ok") & cn["dchi2_win"].notna()
nl = cn[okc & qvalue.null_mask(cn)]
fig, ax = plt.subplots(2, 2, figsize=(TW, 4.9))
lr_e, lf_e = np.log10([10, 20, 30, 40, 60, 90, 130, 200, 600]), np.log10([0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0])
a = ax[0, 0]
tg = cn[okc & (cn["g"] >= 11)]; nf_ = nl[nl["g"] >= 11]
_, lrt, lft = qvalue.coords(tg["g"], tg["rho"], tg["f"]); _, lrn, lfn = qvalue.coords(nf_["g"], nf_["rho"], nf_["f"])
Ht = np.histogram2d(lrt, lft, [lr_e, lf_e])[0] / len(tg); Hn = np.histogram2d(lrn, lfn, [lr_e, lf_e])[0] / len(nf_)
ratio = np.where(Ht > 0, Hn / np.where(Ht > 0, Ht, 1), np.nan)
im = a.pcolormesh(np.arange(len(lr_e)), np.arange(len(lf_e)), np.clip(ratio, 3e-3, 10).T, cmap="viridis", norm=LogNorm(3e-3, 10))
for i_ in range(len(lr_e) - 1):
    for j_ in range(len(lf_e) - 1):
        if np.isfinite(ratio[i_, j_]):
            a.text(i_ + 0.5, j_ + 0.5, f"{ratio[i_, j_]:.2f}" if ratio[i_, j_] < 9.995 else f"{ratio[i_, j_]:.0f}", ha="center", va="center",
                   fontsize=5, color="w" if ratio[i_, j_] < 0.1 else "k")
a.set_xticks(np.arange(len(lr_e)), [f"{10 ** v:.0f}" for v in lr_e]); a.set_yticks(np.arange(len(lf_e)), [f"{10 ** v:g}" for v in lf_e])
a.set_xlabel("fitted $\\rho$ [mas]"); a.set_ylabel("fitted $f$"); a.set_title("null / target density, $G \\geq 11$", fontsize=7.5)
fig.colorbar(im, ax=a, pad=0.02)
# smallest dchi2/win with q < Q_DET, per (rho, f) cell of the map, in one G bin per library
for a, lib, g0 in ((ax[0, 1], "faint", 12.0), (ax[1, 0], "bright", 10.0)):
    qm, ge = QM[lib]
    gi = int(np.digitize(g0, ge) - 1)
    ok_ = qm[gi] < Q_DET
    tmin = np.where(ok_.any(-1), qvalue.T_GRID[np.argmax(ok_, axis=-1)], np.nan)
    rc, fc = 10 ** (0.5 * (qvalue.LR_EDGES[1:] + qvalue.LR_EDGES[:-1])), 10 ** (0.5 * (qvalue.LF_EDGES[1:] + qvalue.LF_EDGES[:-1]))
    im = a.pcolormesh(qvalue.LR_EDGES, qvalue.LF_EDGES, tmin.T, cmap="viridis", norm=LogNorm(0.1, 30), shading="flat")
    a.set_xlim(np.log10(10), np.log10(600)); a.set_ylim(-2, 0)
    a.set_xticks(np.log10([10, 20, 40, 60, 100, 200, 400]), ["10", "20", "40", "60", "100", "200", "400"])
    a.set_yticks(np.log10([0.01, 0.03, 0.1, 0.3, 1]), ["0.01", "0.03", "0.1", "0.3", "1"])
    a.set_xlabel("fitted $\\rho$ [mas]"); a.set_ylabel("fitted $f$")
    a.set_title(f"$\\Delta\\chi^2/N_{{win}}$ needed for q < {Q_DET}, $G$ = {ge[gi]:.2f}–{ge[gi + 1]:.2f}", fontsize=7.5)
    fig.colorbar(im, ax=a, pad=0.02)
a = ax[1, 1]
hb = [1, 1.2, 1.5, 2, 3, 5, 100]
hr = nl["hamp_rel"].to_numpy(float); det = nl["detected"].to_numpy(bool)
cen, frac, err = [], [], []
for lo, hi in zip(hb[:-1], hb[1:]):
    m = (hr >= lo) & (hr < hi)
    if m.sum():
        cen.append(np.sqrt(lo * min(hi, 10))); frac.append(100 * det[m].mean()); err.append(100 * np.sqrt(det[m].mean() * (1 - det[m].mean()) / m.sum()))
a.errorbar(cen, frac, yerr=err, fmt="o-", color="C0", capsize=2, label="in-sample nulls")
th = cn[cn["status"] == "ok"]["hamp_rel"].to_numpy(float)
a2 = a.twinx(); a2.hist(th[np.isfinite(th)], bins=np.geomspace(1, 30, 30), color="0.8", zorder=0)
a2.set_yticks([]); a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
a.set_xscale("log"); a.set_xlabel("$A_\\mathrm{h}$ / selection cut"); a.set_ylabel("detected [%]")
a.legend(fontsize=7, loc="upper left"); a.text(0.98, 0.95, "grey: targets", transform=a.transAxes, ha="right", va="top", fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "thresholds.pdf", dpi=300)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
