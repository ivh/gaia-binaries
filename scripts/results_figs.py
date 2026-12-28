"""Catalogue-level figures, a table and the numbers quoted in the Results section of paper/gaia_pairs.tex.

    uv run scripts/results_figs.py [--cat FULLRUN.parquet] [--ctl CONTROL.parquet]

Local files only (run after finalize.py). Writes paper/figs/{rho_f,sky,det_frac,consistency,separations,cmd,triples,nss_acc,soar}.pdf,
paper/figs/tab_nss_types.tex and the numbers as JSON next to the catalogue (results_numbers.json). Only the columns
`detected` and `cls` define a detection, so the script does not depend on the detection rule.
Inputs besides the catalogues: selections/*.ecsv (SOAR and calibration sets), data/wds/wdsnewerweb*.txt (WDS, precise coordinates), data/xmatch/resolved_pair.parquet
(DR4 nss_resolved_pair rows of the targets, column `target`), data/xmatch/nss_acceleration.parquet (nss_acceleration_astro).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

sys.path.insert(0, str(Path(__file__).parent))
import soar  # noqa: E402
from paths import CATALOGUE  # noqa: E402
from ingest import FAINT_CLOSE, F_FAINT, NEAR_FLOOR_RHO, PAIR_MAX, POOR_FIT, RHO_MAX  # noqa: E402

OUT = Path("paper/figs")
TW, CW = 6.69, 3.46
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
FBINS = [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
NUM = {}


def fcol(i, n):
    return matplotlib.colormaps["viridis"](np.linspace(0, 0.9, n)[i])


def load(path):
    d = pd.read_parquet(path)
    d = d[d["status"] == "ok"].copy()
    d["detected"] = d["detected"].astype(bool)
    d["plx_snr"] = d["parallax"] / d["parallax_error"]
    return d


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", dpi=300)
    plt.close(fig)


def fig_soar(t):
    pairs, NUM["soar"] = soar.validation(t)
    if pairs.empty:
        return
    blue, orange = "#176595", "#bd5000"
    fig, (ax, cdf) = plt.subplots(1, 2, figsize=(TW, 2.45))
    for poor, colour, marker, label in [(False, blue, "o", "Other fits"), (True, orange, "^", "Poor fit")]:
        p = pairs[pairs.poor == poor]
        ax.scatter(p.rho_mas, p.residual, c=colour, marker=marker, s=12 if poor else 6,
                   alpha=0.95 if poor else 0.62, linewidths=0, label=f"{label} ({len(p)})")
    ax.axhline(20, color="0.35", ls=":", lw=0.85)
    ax.set_yscale("log")
    ax.set(xlabel="SOAR separation [mas]", ylabel="Position difference [mas]",
           xlim=(35, 225), xticks=[40, 80, 120, 160, 200], ylim=(0.025, 210))
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.legend(loc="lower right", frameon=False, fontsize=7, handletextpad=0.15, markerscale=1.35)

    cdf.axhline(0.5, color="0.6", ls=":", lw=0.8)
    for r, style, colour, label in [(pairs.residual, "-", "k", "With motion"),
                                     (pairs.static, "--", "0.4", "Without motion")]:
        cdf.ecdf(r, color=colour, lw=1.25, ls=style, label=label)
        cdf.plot(r.median(), 0.5, "o", ms=3.4, color=colour)
    cdf.set_xscale("log")
    cdf.set(xlabel="Position difference [mas]", ylabel="Cumulative fraction",
            xlim=(0.025, 210), ylim=(-0.025, 1.025))
    cdf.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    cdf.legend(loc="lower right", frameon=False, fontsize=7)
    save(fig, "soar")


# ---------------------------------------------------------------- rho-f plane of the detections
def fig_rho_f(t, c):
    fig, axs = plt.subplots(1, 2, figsize=(TW, 2.6), sharey=True)
    xb = np.geomspace(25, PAIR_MAX, 40); yb = np.geomspace(0.01, 1.0, 45)
    for ax, d, lab in ((axs[0], t, "targets"), (axs[1], c, "control sample (1 %, no selection)")):
        x = d[d["detected"]]
        h, _, _ = np.histogram2d(x["rho"], x["f"].clip(0.01, 0.999), bins=[xb, yb])
        im = ax.pcolormesh(xb, yb, np.ma.masked_equal(h.T, 0), cmap="viridis", norm=matplotlib.colors.LogNorm(), rasterized=True)
        fig.colorbar(im, ax=ax, label="detections per cell", pad=0.01)
        ax.axvline(NEAR_FLOOR_RHO, color="C3", lw=0.8, ls="--")
        ax.add_patch(plt.Rectangle((25, 0.01), FAINT_CLOSE - 25, F_FAINT - 0.01, fill=False, ec="C1", lw=1))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(25, PAIR_MAX); ax.set_ylim(0.01, 1)
        ax.xaxis.set_major_locator(FixedLocator([30, 40, 60, 100, 150, 250])); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("$\\rho$ [mas]"); ax.set_title(f"{lab}: {len(x):,} detections".replace(",", " "), fontsize=7.5)
    axs[0].set_ylabel("flux ratio $f$")
    axs[0].text(NEAR_FLOOR_RHO * 0.97, 0.7, "near floor", color="C3", fontsize=6, ha="right", rotation=90)
    axs[0].text(27, 0.11, "faint_close", color="C1", fontsize=6)
    save(fig, "rho_f")
    NUM["n_fitted"] = len(t); NUM["n_detected"] = int(t["detected"].sum())
    for prefix, d in (("", t), ("ctl_", c)):
        NUM[prefix + "n_outside"] = int((d.cls == "outside_range").sum())
        NUM[prefix + "n_secondary_pair"] = int(((d.cls == "pair") & d.warn.str.contains("dr4_secondary")).sum())
        for w in ("dr4_secondary", "near_neighbour", "poor_fit"):
            NUM[f"{prefix}n_{w}_det"] = int((d["detected"] & d.warn.str.contains(w)).sum())
        NUM[prefix + "n_200_250"] = int(((d.cls == "pair") & (d["rho"] > 200)).sum())
        NUM[prefix + "n_f_lt_0.02"] = int((d["detected"] & (d["f"] < 0.02)).sum())
    NUM["ctl_pair"] = int((c.cls == "pair").sum())
    NUM["n_pair"] = int((t["cls"] == "pair").sum()); NUM["n_near_floor"] = int((t["cls"] == "near_floor").sum())
    NUM["ctl_fitted"] = len(c); NUM["ctl_detected"] = int(c["detected"].sum())


# ---------------------------------------------------------------- sky distribution, PA isotropy
def pa_of_ecliptic_north(ra, dec):
    c = SkyCoord(ra * u.deg, dec * u.deg)
    e = c.barycentrictrueecliptic
    n = SkyCoord(lon=e.lon, lat=e.lat + 0.01 * u.deg, frame="barycentrictrueecliptic").icrs
    return c.position_angle(n).deg, e.lon.deg, e.lat.deg


def fig_sky(t):
    _, lon, lat = pa_of_ecliptic_north(t["ra"].to_numpy(), t["dec"].to_numpy())
    fig = plt.figure(figsize=(TW, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1])
    ax = fig.add_subplot(gs[0], projection="mollweide")
    lb = np.linspace(-180, 180, 73); sb = np.linspace(-1, 1, 37)
    x = -((lon + 180) % 360 - 180)       # east to the left
    s = np.sin(np.radians(lat))
    n, _, _ = np.histogram2d(x, s, bins=[lb, sb])
    k, _, _ = np.histogram2d(x[t["detected"].to_numpy()], s[t["detected"].to_numpy()], bins=[lb, sb])
    frac = np.ma.masked_where(n < 20, k / np.maximum(n, 1))
    im = ax.pcolormesh(np.radians(lb), np.arcsin(sb), frac.T, cmap="viridis", vmin=0, vmax=1, rasterized=True)
    ax.set_xticklabels([]); ax.tick_params(labelsize=5.5); ax.grid(lw=0.3, alpha=0.5)
    fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.04, label="detected fraction (ecliptic coordinates)")
    NUM["sky_frac_p10_p90"] = [round(float(v), 3) for v in np.percentile(frac.compressed(), [10, 90])]
    # PA relative to ecliptic north, for well-measured pairs
    p = t[(t["cls"] == "pair") & (t["rho"] >= 60) & (t["f"] >= 0.1)]
    pan, _, plat = pa_of_ecliptic_north(p["ra"].to_numpy(), p["dec"].to_numpy())
    pa_e = (p["pa"].to_numpy() - pan) % 180
    ax2 = fig.add_subplot(gs[1])
    edges = np.linspace(0, 180, 13)
    NUM["pa_ecl"] = {}
    for i, (lo, hi) in enumerate(((0, 20), (20, 45), (45, 90))):
        m = (np.abs(plat) >= lo) & (np.abs(plat) < hi)
        h, _ = np.histogram(pa_e[m], bins=edges)
        rel = h / h.mean()
        ax2.step(edges, np.r_[rel, rel[-1]], where="post", color=["C0", "C1", "0.3"][i], lw=1.2,
                 label=f"$|\\beta|$ = {lo}–{hi}°")
        chi2 = float(np.sum((h - h.mean()) ** 2 / h.mean()))
        NUM["pa_ecl"][f"{lo}-{hi}"] = dict(n=int(m.sum()), max_over_min=round(float(h.max() / h.min()), 3), chi2_11dof=round(chi2, 1))
    ax2.axhline(1, color="k", lw=0.5)
    ax2.set_xlim(0, 180); ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_xlabel("PA from ecliptic north (mod 180°) [deg]"); ax2.set_ylabel("relative frequency")
    ax2.legend(fontsize=6, loc="lower center")
    ax2.set_title("$\\rho \\geq 60$ mas, $f \\geq 0.1$", fontsize=7.5)
    save(fig, "sky")


# ---------------------------------------------------------------- detected fraction against selection and data
def fig_det_frac(t):
    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.2), sharey=True)
    NUM["det_frac"] = {}
    for a, col, edges, lab, log in ((ax[0], "hamp_rel", [1, 1.2, 1.5, 2, 3, 5, 10, 30], "$A_\\mathrm{h}$ / selection cut", True),
                                    (ax[1], "n_tr", [20, 40, 55, 70, 85, 100, 130, 180], "transits $N_\\mathrm{tr}$", False),
                                    (ax[2], "g", [6, 9, 10, 11, 11.5, 12, 12.5, 13], "$G$", False)):
        v = t[col].to_numpy(float); det = t["detected"].to_numpy(bool)
        cen, fr, er = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (v >= lo) & (v < hi)
            if m.sum() < 50:
                continue
            k = det[m].mean()
            cen.append(np.median(v[m])); fr.append(100 * k); er.append(100 * np.sqrt(k * (1 - k) / m.sum()))
            NUM["det_frac"].setdefault(col, {})[f"{lo}-{hi}"] = dict(n=int(m.sum()), frac=round(float(k), 3))
        a.errorbar(cen, fr, yerr=er, fmt="o-", color="C0", ms=3, lw=1, capsize=1.5)
        a2 = a.twinx(); a2.hist(v[np.isfinite(v)], bins=np.geomspace(edges[0], edges[-1], 30) if log else np.linspace(edges[0], edges[-1], 30), color="0.85", zorder=0)
        a2.set_yticks([]); a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
        if log:
            a.set_xscale("log")
        a.set_xlabel(lab); a.set_xlim(edges[0], edges[-1])
    ax[0].set_ylabel("detected [%]"); ax[0].set_ylim(0, 100)
    ax[2].text(0.97, 0.05, "grey: targets", transform=ax[2].transAxes, ha="right", fontsize=6)
    save(fig, "det_frac")


# ---------------------------------------------------------------- physical consistency
def ms_offset(t, c):
    """M_G above a main-sequence ridge for K dwarfs with precise parallaxes; ridge from RUWE < 1.1 control nulls."""
    def kd(x):
        return x[(x["plx_snr"] > 20) & (x["bp_rp"] > 0.95) & (x["bp_rp"] < 1.6) & (x["abs_g"] > 4.8)]
    ref = kd(c[(c["ruwe"] < 1.1) & (c["cls"] == "null")])
    pc = np.polyfit(ref["bp_rp"], ref["abs_g"], 2)
    pc[-1] += np.median(ref["abs_g"] - np.polyval(pc, ref["bp_rp"]))
    off = lambda x: (x["abs_g"] - np.polyval(pc, x["bp_rp"])).to_numpy()
    NUM["ms_ref_n"] = len(ref)
    NUM["ms_ref_width_mad"] = round(float(1.4826 * np.median(np.abs(off(ref)))), 3)
    return kd, off


def binned_median(x, y, bins):
    out = []
    for lo, hi in bins:
        m = (x >= lo) & (x < hi)
        if m.sum() < 10:
            continue
        v = y[m]; med = np.median(v)
        out.append((np.median(x[m]), med, 1.2533 * 1.4826 * np.median(np.abs(v - med)) / np.sqrt(m.sum()), int(m.sum())))
    return np.array(out)


def fig_consistency(t, c):
    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.45))
    # (a) height above the main sequence against f
    kd, off = ms_offset(t, c)
    NUM["ms_offset"] = {}
    for d, lab, col, mk in ((t, "targets", "C0", "o"), (c, "control", "C1", "s")):
        x = kd(d[d["cls"] == "pair"])
        b = binned_median(x["f"].to_numpy(), off(x), FBINS)
        ax[0].errorbar(b[:, 0], b[:, 1], yerr=b[:, 2], fmt=mk + "-", color=col, ms=3, lw=1, capsize=1.5, label=f"{lab}, detected")
        NUM["ms_offset"][lab] = [[round(float(v), 3) for v in r] for r in b]
    nul = kd(t[t["cls"] == "null"])
    NUM["ms_offset"]["target_nulls_median"] = round(float(np.median(off(nul))), 3)
    ax[0].axhline(NUM["ms_offset"]["target_nulls_median"], color="0.5", ls=":", lw=1, label="targets, not detected")
    ff = np.linspace(0, 1, 50)
    ax[0].plot(ff, -2.5 * np.log10(1 + ff), "k--", lw=1, label="$-2.5\\log(1+f)$")
    ax[0].set_ylim(0.15, -0.95); ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("flux ratio $f$"); ax[0].set_ylabel("$\\Delta M_G$ above main sequence [mag]")
    ax[0].legend(fontsize=5.5, loc="lower left"); ax[0].set_title("K dwarfs, $\\varpi/\\sigma_\\varpi > 20$", fontsize=7.5)
    # (b) relative tangential velocity against the escape speed at the projected separation (3 Msun)
    p = t[(t["cls"] == "pair") & (t["parallax"] > 0) & t["sep_au"].notna()].copy()
    e_mu = np.hypot(p["e_mu_ra"], p["e_mu_dec"]) / np.sqrt(2)
    vesc = 2 * np.pi * np.sqrt(2 * 3.0 / p["sep_au"])          # au/yr
    r = (p["mu_rel"] / p["parallax"]) / vesc
    r_lo = ((p["mu_rel"] - 2 * e_mu).clip(lower=0) / p["parallax"]) / vesc
    # fits without a valid error (NaN) cannot tell: leave them out of the 2-sigma fractions
    above = lambda m: round(float((r_lo[m & e_mu.notna()] > 1).mean()), 4)
    NUM["unbound"] = dict(all=above(True), no_error=round(float(e_mu.isna().mean()), 4))
    for i, (lo, hi) in enumerate(((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01))):
        m = (p["f"] >= lo) & (p["f"] < hi)
        v = np.sort(r[m].to_numpy())
        ax[1].plot(v, 1 - np.arange(len(v)) / len(v), color=fcol(i, 4), lw=1.2, label=f"$f$ = {lo}–{min(hi, 1)}")
        NUM["unbound"][f"f{lo}-{hi}"] = dict(n=int(m.sum()), point=round(float((r[m] > 1).mean()), 4), lo2sig=above(m))
    for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 1e9)):
        m = (p["parallax"] >= lo) & (p["parallax"] < hi)
        NUM["unbound"][f"plx{lo}-{hi:g}"] = above(m)
    ax[1].axvline(1, color="k", lw=0.6, ls="--")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(1e-2, 1e3); ax[1].set_ylim(1e-3, 1.05)
    ax[1].set_xlabel("$v_\\mathrm{rel,tan} / v_\\mathrm{esc}(\\rho, 3\\,M_\\odot)$"); ax[1].set_ylabel("fraction above")
    ax[1].legend(fontsize=5.5, loc="lower left")
    # (c) direction of the fitted acceleration relative to -rho (gravity points from the companion to the primary)
    q = t[(t["cls"] == "pair") & (t["model"] == "quad")].copy()
    e_a = np.hypot(q["e_acc_ra"], q["e_acc_dec"]) / np.sqrt(2)
    sig = q["acc_rel"] / e_a
    edges = np.linspace(0, 180, 19)
    NUM["acc"] = {}
    for lo, col, lab in ((0, "0.6", "all quad pairs"), (5, "C0", "$|a| > 5\\sigma$")):
        m = sig > lo if lo else sig.isna() | (sig >= 0)   # all pairs, or those with a valid error
        ang = q["quad_acc_angle"][m]
        ax[2].hist(ang, bins=edges, density=True, histtype="stepfilled" if lo == 0 else "step", color=col, lw=1.2,
                   label=f"{lab} ({m.sum()})")
        NUM["acc"][f"sig>{lo}"] = dict(n=int(m.sum()), within30=round(float((ang < 30).mean()), 3), beyond90=round(float((ang > 90).mean()), 3),
                                      mdyn_min_median=round(float(q["quad_mdyn_min"][m].median()), 2))
    ax[2].axhline(1 / 180, color="k", ls="--", lw=0.8, label="random direction")
    ax[2].set_xlim(0, 180); ax[2].set_xticks([0, 45, 90, 135, 180])
    ax[2].set_xlabel("angle between $\\vec a_\\mathrm{rel}$ and $-\\vec\\rho$ [deg]"); ax[2].set_ylabel("density [deg$^{-1}$]")
    ax[2].legend(fontsize=5.5, loc="upper right")
    save(fig, "consistency")


# ---------------------------------------------------------------- separations in au, flux ratios, twins against RUWE
def fig_separations(t, c):
    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.4))
    sb = np.linspace(0, 3.5, 36)
    NUM["sep_au"] = {}
    for d, lab, col, w in ((t, "targets", "C0", 1.0), (c, "control $\\times$100", "C1", 100.0)):
        x = d[d["detected"] & (d["plx_snr"] > 5) & (d["sep_au"] > 0)]
        ls = np.log10(x["sep_au"])
        ax[0].hist(ls, bins=sb, weights=np.full(len(x), w / (sb[1] - sb[0])), histtype="step", color=col, lw=1.2, label=lab)
        NUM["sep_au"][lab.split()[0]] = dict(n=len(x), median=round(float(x["sep_au"].median()), 1),
                                            p5_p95=[round(float(v), 1) for v in np.percentile(x["sep_au"], [5, 95])])
    ax[0].set_yscale("log"); ax[0].set_xlabel("$\\log_{10}$ projected separation [au]"); ax[0].set_ylabel("detections per dex")
    ax[0].legend(fontsize=6, loc="upper left"); ax[0].set_title("$\\varpi/\\sigma_\\varpi > 5$", fontsize=7.5)
    # f distribution in separation bins (targets, rho >= 60 mas where the f range is complete down to f ~ 0.1)
    x = t[(t["cls"] == "pair") & (t["rho"] >= 60) & (t["plx_snr"] > 5)]
    fb = np.linspace(0, 1, 21)
    sbins = ((0, 20), (20, 50), (50, 100), (100, 300), (300, 1e5))
    NUM["f_by_sep"] = {}
    for i, (lo, hi) in enumerate(sbins):
        m = (x["sep_au"] >= lo) & (x["sep_au"] < hi)
        lab = f"{lo}–{hi:g} au" if hi < 1e5 else f"> {lo} au"
        ax[1].hist(x["f"][m].clip(0, 0.999), bins=fb, density=True, histtype="step", lw=1.1, color=fcol(i, len(sbins)), label=f"{lab} ({m.sum()})")
        NUM["f_by_sep"][lab] = dict(n=int(m.sum()), twin06=round(float((x["f"][m] > 0.6).mean()), 3))
    ax[1].set_yscale("log"); ax[1].set_xlabel("flux ratio $f$ ($\\rho \\geq 60$ mas)"); ax[1].set_ylabel("density")
    ax[1].legend(fontsize=5.5, loc="upper right")
    # twin fraction against RUWE
    rb = [0, 1.1, 1.2, 1.4, 2, 4, 1e9]
    NUM["twins_vs_ruwe"] = {}
    for d, lab, col, mk in ((c, "control", "C1", "s"), (t, "targets", "C0", "o")):
        x = d[d["detected"] & (d["rho"] >= 60)]
        cen, fr, er = [], [], []
        for lo, hi in zip(rb[:-1], rb[1:]):
            m = (x["ruwe"] >= lo) & (x["ruwe"] < hi)
            if m.sum() < 20:
                continue
            k = (x["f"][m] > 0.6).mean()
            cen.append(np.median(x["ruwe"][m])); fr.append(100 * k); er.append(100 * np.sqrt(k * (1 - k) / m.sum()))
            NUM["twins_vs_ruwe"].setdefault(lab, {})[f"{lo}-{hi:g}"] = dict(n=int(m.sum()), f06=round(float(k), 3))
        ax[2].errorbar(cen, fr, yerr=er, fmt=mk + "-", color=col, ms=3, lw=1, capsize=1.5, label=lab)
    ax[2].set_xscale("log"); ax[2].xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 5, 10]))
    ax[2].xaxis.set_minor_locator(NullLocator()); ax[2].xaxis.set_major_formatter(ScalarFormatter()); ax[2].set_xlabel("RUWE"); ax[2].set_ylabel("$f > 0.6$ among detections [%]")
    ax[2].legend(fontsize=6); ax[2].set_title("$\\rho \\geq 60$ mas", fontsize=7.5)
    save(fig, "separations")


# ---------------------------------------------------------------- colour-magnitude diagram, detected fraction per cell
def fig_cmd(t):
    x = t[(t["plx_snr"] > 5) & t["bp_rp"].notna() & t["abs_g"].notna()]
    xb = np.linspace(-0.2, 3.2, 52); yb = np.linspace(-5, 10, 70)
    n, _, _ = np.histogram2d(x["bp_rp"], x["abs_g"], bins=[xb, yb])
    k, _, _ = np.histogram2d(x["bp_rp"][x["detected"]], x["abs_g"][x["detected"]], bins=[xb, yb])
    fig, ax = plt.subplots(figsize=(CW, 3.1))
    im = ax.pcolormesh(xb, yb, np.ma.masked_where(n < 10, k / np.maximum(n, 1)).T, cmap="viridis", vmin=0, vmax=1, rasterized=True)
    ax.contour(0.5 * (xb[1:] + xb[:-1]), 0.5 * (yb[1:] + yb[:-1]), np.log10(n.T + 1), levels=[1, 2, 3], colors="w", linewidths=0.5)
    ax.invert_yaxis(); ax.set_xlabel("$G_\\mathrm{BP} - G_\\mathrm{RP}$"); ax.set_ylabel("$M_G$")
    fig.colorbar(im, ax=ax, label="detected fraction of the targets", pad=0.01)
    save(fig, "cmd")
    giants = x["abs_g"] < 2.5
    NUM["det_frac_dwarfs"] = round(float(x["detected"][~giants & (x["bp_rp"] > 0.6)].mean()), 3)
    NUM["det_frac_mg_lt_2.5"] = round(float(x["detected"][giants].mean()), 3)


# ---------------------------------------------------------------- DR4 NSS solution types
NSS_GROUPS = [("Orbital", ["Orbital"]), ("OrbitalAlternative", ["OrbitalAlternative"]),
              ("OrbitalPoorlyConstrained", ["OrbitalPoorlyConstrained"]), ("AstroSpectroSB1/SB2", ["AstroSpectroSB1", "AstroSpectroSB2"]),
              ("SB1", ["SB1", "SB1ScanAngleK1", "SB1ScanAngleK12"]), ("SB2", ["SB2", "SB2ScanAngleK1", "SB2ScanAngleK12"]),
              ("Eclipsing (incl. spectroscopic)", ["EclipsingBinary", "EclipsingSpectroSB1", "EclipsingSpectroSB2"])]


def tab_nss(t, acc_path=None):
    rows = []
    for name, types in NSS_GROUPS:
        m = t["nss_type"].isin(types)
        rows.append((name, int(m.sum()), int((m & t["detected"]).sum())))
    known = [x for _, ts in NSS_GROUPS for x in ts]
    m = t["nss_type"].notna() & ~t["nss_type"].isin(known)
    rows.append(("other", int(m.sum()), int((m & t["detected"]).sum())))
    m = t["nss_type"].isna()
    rows.append(("no two-body orbit", int(m.sum()), int((m & t["detected"]).sum())))
    if acc_path and Path(acc_path).exists():  # nss_acceleration_astro: a separate table, overlaps the rows above
        m = t["source_id"].isin(pd.read_parquet(acc_path, columns=["source_id"])["source_id"])
        rows.append(("acceleration solution", int(m.sum()), int((m & t["detected"]).sum())))
    NUM["nss_types"] = {r[0]: dict(n=r[1], det=r[2]) for r in rows}
    lines = ["\\begin{table}", "  \\caption{Detected fraction of the targets by \\gdr{} NSS orbital solution type.}",
             "  \\label{tab:nss_types}", "  \\centering", "  \\begin{tabular}{lrrr}", "  \\hline\\hline",
             "  NSS solution & $N$ & detected & \\% \\\\", "  \\hline"]
    for name, n, k in rows:
        lines.append(f"  {name} & {n} & {k} & {100 * k / max(n, 1):.1f} \\\\")
    lines += ["  \\hline", "  \\end{tabular}",
              "  \\tablefoot{Orbital and AstroSpectroSB1 hosts with $a(1+e) < 10$\\mas{} are the in-sample nulls. Acceleration "
              "solutions (\\texttt{nss\\_acceleration\\_astro}, all but five of type JerkColour) are counted separately.}", "\\end{table}"]
    (OUT / "tab_nss_types.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- WDS: known or new
def wds_known(t, wds_glob):
    rows = []
    for fn in sorted(glob.glob(wds_glob)):
        for L in open(fn, errors="replace"):
            if len(L) < 130 or not L[:1].isdigit():
                continue
            pc = L[112:130].strip()
            try:
                rho = float(L[52:57]) if L[52:57].strip() else np.nan
                ra = (int(pc[0:2]) + int(pc[2:4]) / 60 + float(pc[4:9]) / 3600) * 15
                de = (-1 if pc[9] == "-" else 1) * (int(pc[10:12]) + int(pc[12:14]) / 60 + float(pc[14:18]) / 3600)
            except (ValueError, IndexError):
                continue
            rows.append((ra, de, rho))
    if not rows:
        print("no WDS file, skipping the known/new count")
        return
    w = np.array(rows)
    x = t[t["detected"]]
    i, s, _ = SkyCoord(x["ra"].to_numpy() * u.deg, x["dec"].to_numpy() * u.deg).match_to_catalog_sky(
        SkyCoord(w[:, 0] * u.deg, w[:, 1] * u.deg))
    m = s.arcsec < 5
    NUM["wds"] = dict(n_wds=len(w), det_with_wds_5as=int(m.sum()), det_wds_lt1as=int((m & (w[i, 2] < 1)).sum()),
                      det_wds_lt0p3as=int((m & (w[i, 2] < 0.3)).sum()), n_det=len(x))


# ---------------------------------------------------------------- triples: DR4 resolved companion of a detected pair
def fig_triples(t, path):
    if not Path(path).exists():
        print(f"no {path}, skipping triples")
        return
    rp = pd.read_parquet(path)
    rp = rp.loc[rp.groupby("target")["separation"].idxmin()]        # nearest resolved companion per target
    x = t[t["cls"] == "pair"].merge(rp[["target", "separation", "g_primary", "g_secondary"]], left_on="source_id", right_on="target")
    ratio = x["separation"] / x["rho"]
    NUM["triples"] = dict(targets_with_resolved=int(t["source_id"].isin(rp["target"]).sum()), pairs_with_resolved=len(x),
                          ratio_median=round(float(ratio.median()), 1), ratio_p5_p95=[round(float(v), 1) for v in np.percentile(ratio, [5, 95])])
    fig, ax = plt.subplots(figsize=(CW, 2.3))
    ax.hist(np.log10(ratio), bins=np.linspace(0, 3, 31), color="C0", histtype="stepfilled", alpha=0.8)
    ax.set_xlabel("$\\log_{10}$ (resolved separation / image $\\rho$)"); ax.set_ylabel("detected pairs")
    ax.set_title(f"{len(x)} pairs with a DR4 resolved companion", fontsize=7.5)
    save(fig, "triples")


# ---------------------------------------------------------------- DR4 photocentre accelerations (nss_acceleration_astro)
def fig_nss_acc(t, path):
    """An unresolved companion pulls the photocentre towards itself (k = beta - B < 0, Eq. photo): the DR4 photocentre
    acceleration should point along +rho of the fitted companion, and opposite to the relative acceleration."""
    if not Path(path).exists():
        print(f"no {path}, skipping accelerations")
        return
    a = pd.read_parquet(path).sort_values("significance", ascending=False).drop_duplicates("source_id")
    x = t.merge(a.drop(columns=[c for c in ("parallax", "parallax_error", "pmra", "pmdec") if c in a]), on="source_id")
    d = x[x["cls"] == "pair"].copy()
    ar, ad = d["acceleration_ra"], d["acceleration_dec"]
    d["sig"] = np.hypot(ar / d["acceleration_ra_error"], ad / d["acceleration_dec_error"])
    d["ang"] = np.degrees(np.arccos(np.clip((ar * d["dra"] + ad * d["ddec"]) / np.hypot(ar, ad) / np.hypot(d["dra"], d["ddec"]), -1, 1)))
    res = dict(targets=len(x), targets_detected=int(x["detected"].sum()), types=x["solution_type"].value_counts().to_dict(), pairs=len(d))
    for s0 in (5, 20):
        for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)):
            m = (d["sig"] > s0) & (d["f"] >= lo) & (d["f"] < hi)
            res[f"sig>{s0}_f{lo}-{hi}"] = dict(n=int(m.sum()), within30=round(float((d["ang"][m] < 30).mean()), 3),
                                              toward=round(float((d["ang"][m] < 90).mean()), 3))
    q = d[d["model"] == "quad"]
    cq = (q["acceleration_ra"] * q["acc_ra"] + q["acceleration_dec"] * q["acc_dec"]) / np.hypot(q["acceleration_ra"], q["acceleration_dec"]) / np.hypot(q["acc_ra"], q["acc_dec"])
    res["quad"] = dict(n=len(q), antiparallel=round(float((cq < 0).mean()), 3), median_cos=round(float(np.median(cq)), 2))
    NUM["nss_acc"] = res
    fig, ax = plt.subplots(figsize=(CW, 2.3))
    bins = np.linspace(0, 180, 19)
    for s0, col in ((5, "C0"), (20, "C1")):
        m = d["sig"] > s0
        ax.hist(d["ang"][m], bins=bins, histtype="step", lw=1.4, color=col, density=True,
                label=f"$|a_\\mathrm{{phot}}|/\\sigma > {s0}$ ({m.sum()})")
    ax.plot([0, 180], [1 / 180, 1 / 180], "k:", lw=1, label="random")
    ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_xlabel("angle between DR4 $\\vec a_\\mathrm{phot}$ and $\\vec\\rho$ [deg]"); ax.set_ylabel("density")
    ax.legend(fontsize=6.5)
    save(fig, "nss_acc")


# ---------------------------------------------------------------- numbers behind the separation limit and the nulls
def numbers_range(t, acc_path):
    acc = t["cls"].isin(["pair", "outside_range"])
    red = t["chi2_lin"].where(t["model"] != "quad", t["chi2_quad"]).astype(float) / t["dof"].astype(float)
    bad = (red > POOR_FIT) | t["warn"].fillna("").str.contains("dr4_secondary")
    null = t["nss_type"].isin(["Orbital", "AstroSpectroSB1"]) & (t["nss_rmax"].astype(float) < 10)
    res = {}
    for lo, hi in ((40, 120), (120, 200), (200, 250), (250, 300), (300, RHO_MAX)):
        m = acc & (t["rho"] >= lo if lo == 40 else t["rho"] > lo) & (t["rho"] <= hi)
        res[f"{lo}-{hi:.0f}"] = dict(n=int(m.sum()), red_chi2_gt1=round(float((red[m] > 1).mean()), 4), poor_or_secondary=round(float(bad[m].mean()), 4),
                                     f_lt_002=round(float((t["f"][m] < 0.02).mean()), 3), nulls=int((m & null).sum()))
    NUM["range"] = res
    d = t[t["detected"]]
    NUM["no_error"] = {k: dict(n=int(m.sum()), frac=round(float(d["e_rho"][m].isna().mean()), 4)) for k, m in
                       (("all", d["f"] > -1), ("f<0.1", d["f"] < 0.1), ("f>0.3", d["f"] > 0.3), ("f<0.02", d["f"] < 0.02))}
    NUM["red_chi2_median"] = round(float(red.median()), 3)
    NUM["nulls"] = dict(n=int(null.sum()), P_gt_1yr=round(float((t["nss_period"].astype(float)[null] > 365.25).mean()), 3))
    faint = t["g"] >= 11
    cell = t["rho"].between(40, 60) & t["f"].between(0.1, 0.2)
    NUM["nulls"]["target_over_null_40-60_f0.1-0.2"] = round(float(cell[faint].mean() / cell[faint & null].mean()), 1)
    if Path(acc_path).exists():
        a = pd.read_parquet(acc_path).sort_values("significance", ascending=False).drop_duplicates("source_id")
        x = t.assign(bad=bad)[acc].merge(a[["source_id"] + [c for c in a if c.startswith("acceleration_")]], on="source_id")
        ar, ad = x["acceleration_ra"], x["acceleration_dec"]
        sig = np.hypot(ar / x["acceleration_ra_error"], ad / x["acceleration_dec_error"])
        ang = np.degrees(np.arccos(np.clip((ar * x["dra"] + ad * x["ddec"]) / np.hypot(ar, ad) / np.hypot(x["dra"], x["ddec"]), -1, 1)))
        for lo, hi in ((40, 200), (200, 250)):
            for lab, b in (("good", False), ("poor_or_secondary", True)):
                m = (sig > 5) & (x["bad"] == b) & (x["rho"] > lo) & (x["rho"] <= hi)
                NUM["range"][f"acc_{lo}-{hi}_{lab}"] = dict(n=int(m.sum()), within30=int((ang[m] < 30).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default=f"{CATALOGUE}/fullrun.parquet")
    ap.add_argument("--ctl", default=f"{CATALOGUE}/control.parquet")
    ap.add_argument("--wds", default="data/wds/wdsnewerweb*.txt")
    ap.add_argument("--resolved", default="data/xmatch/resolved_pair.parquet")
    ap.add_argument("--acc", default="data/xmatch/nss_acceleration.parquet")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t, c = load(a.cat), load(a.ctl)
    fig_soar(t)
    fig_rho_f(t, c)
    fig_sky(t)
    fig_det_frac(t)
    fig_consistency(t, c)
    fig_separations(t, c)
    fig_cmd(t)
    tab_nss(t, a.acc)
    wds_known(t, a.wds)
    fig_triples(t, a.resolved)
    fig_nss_acc(t, a.acc)
    numbers_range(t, a.acc)
    out = Path(a.cat).with_name("results_numbers.json")
    out.write_text(json.dumps(NUM, indent=1))
    print(json.dumps(NUM, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
