"""Figures nss_orbits and thresholds of paper/gaia_pairs.tex, from the catalogue and the q map. Those of the validation come from scripts/paper_v2.py.

    uv run scripts/paper_figs.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table

OUT = Path("paper/figs")
# drawn at printed size (A&A text width 17 cm, column 8.8 cm) so that the fonts stay 7-8 pt in print
TW, CW = 6.69, 3.46
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
import sys
sys.path.insert(0, str(Path(__file__).parent))
import qvalue  # noqa: E402
from ingest import CATALOGUE, Q_DET, Q_MAP  # noqa: E402
from paths import NSS_ORBITS  # noqa: E402

QM = qvalue.load(Q_MAP)


# ---------------------------------------------------------------- 1. DR4 NSS photocentre orbits (P 2-6 yr)
ns = Table.read(f"{NSS_ORBITS}/summary.ecsv").to_pandas()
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
det = ns[ns["det"]]
ax[2].scatter(det["P_nss"], det["P_free"], s=8, c=np.where(det["ti_corr"].abs() > 0.9, "C0", "C3"), alpha=0.7, lw=0)
ax[2].plot([1.5, 7], [1.5, 7], "k--", lw=1)
ax[2].set_xlim(1.5, 6.5); ax[2].set_ylim(0, 12)
ax[2].set_xlabel("$P$ of the NSS orbit [yr]"); ax[2].set_ylabel("$P$ of the free Keplerian fit [yr]")
ax[2].plot([], [], "o", ms=4, color="C0", label="orbit shape as NSS ($|r| > 0.9$)")
ax[2].plot([], [], "o", ms=4, color="C3", label="different shape"); ax[2].legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "nss_orbits.pdf", dpi=300)

# ---------------------------------------------------------------- 2. where nulls land, the dchi2 needed for detection, false alarms against A_h
from matplotlib.colors import LogNorm  # noqa: E402
cn = pd.read_parquet(CATALOGUE / "fullrun.parquet")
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
