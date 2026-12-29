"""Validation tables, numbers and figures of the paper for the v2 LSF, from the fits of scripts/lsf_v2.py.

    uv run scripts/paper_v2.py gvrc --clean  # -> paper/figs/{resolved_calib,faint_validation}.pdf, data/lsf_v2/paper_clean.txt (LaTeX rows and numbers of the main text)
    uv run scripts/paper_v2.py gvr           # the comparison with v1 on the same windows (App. app:v1) -> data/lsf_v2/paper.txt, no figures
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import lsf_v2_eval as E  # noqa: E402

ROOT = E.ROOT
CLEAN = "--clean" in sys.argv
if CLEAN:
    E.FITS = E.final()
V = sys.argv[1]
BOTH = (V,) if CLEAN else ("released", V)
TW = 6.69
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "pdf.fonttype": 42, "legend.fontsize": 6.5})
out = open(ROOT / f"data/lsf_v2/paper{'_clean' if CLEAN else ''}.txt", "w")
rob = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def say(*a):
    print(*a)
    print(*a, file=out)


def pick(name, v):
    t = E.load(name)
    lin = {f.name: Table.read(f)[0] for f in (E.FITS / name / v / "lin").glob("*_joint.ecsv")}
    t = t[t.v == v].copy()
    t["acc_gain"] = [(lin[f"{n}_joint.ecsv"]["chi2"] - Table.read(E.FITS / name / v / "quad" / f"{n}_joint.ecsv")[0]["chi2"]) / w for n, w in zip(t.name, t.n_win)]
    return t


# --- ORB6 -----------------------------------------------------------------------------------------------------------
sgn = lambda x, d: f"${x:+.{d}f}$" if round(x, d) else f"${0:.{d}f}$"
orb = {}
for v in BOTH:
    t = pick("orb6", v)
    orb[v] = E.offsets(t, t.orb_dra, t.orb_ddec)
cal = Table.read(ROOT / "data/calib_targets.ecsv").to_pandas()
cal.index = cal.source_id.astype(str)
t = orb[V].set_index("name")
b = t.loc[[i for i in cal.sort_values("rho2017").index if i in t.index]]
b = b.sort_values("rho_t")
say("% ORB6 table")
for i, r in b.iterrows():
    c = cal.loc[i]
    say(f"  {' '.join(str(c['name']).split()):9s} & {c.g:.1f} & {c.P:.1f} & ${c.v2 - c.v1:+.2f}$ & {r.n_tr} & {r.f:.2f} & {r.tref:.1f} & {r.model[0]} & {r.acc_gain:.2f} & {r.rho:.1f} & {r.rho_t:.1f} & "
        f"{sgn(r.drho / r.rho_t, 2)} & {sgn(r.dpa, 1)} & {r.dpos:.1f} \\\\")
for v in BOTH:
    q = orb[v].set_index("name").loc[b.index]
    k = q[[' '.join(str(cal.loc[i, 'name']).split()) != "HU 1320" for i in q.index]]
    d = 100 * k.drho / k.rho_t
    dm = np.abs(-2.5 * np.log10(q.f.astype(float)) - (cal.loc[q.index].v2 - cal.loc[q.index].v1).abs())
    say(f"% {v}: 13 pairs, median |dpos| {k.dpos.median():.2f}, drho/rho mean {d.mean():+.1f} sd {d.std():.1f} %, rms dPA {np.sqrt((k.dpa**2).mean()):.2f}, |dmag - dV| < 0.2: {(dm < 0.2).sum()} of 14, f min {q.f.min():.2f}")
    h = q[~q.index.isin(k.index)].iloc[0]
    say(f"%   HU 1320: dpos {h.dpos:.1f}, chi2 on the ORB6 track minus best fit {h.chi2_orb6track - h.chi2:.0f}")
    red = orb[v].set_index("name").drop(b.index)
    say(f"%   red pairs: {len(red)}, median |dpos| {red.dpos.median():.1f}, ORB6 track fits better for {(red.chi2_orb6track < red.chi2).sum()}, largest |drho/rho| {100 * (red.drho / red.rho_t).abs().max():.0f} %")

# --- DR4 resolved pairs ---------------------------------------------------------------------------------------------
sel = Table.read(ROOT / "selections/resolved_calib.ecsv").filled(0).to_pandas()
sel.index = sel.target.astype(str)
LIGHT = Table.read(ROOT / "data/lsf_v2/resolved_light.ecsv").to_pandas()  # resolved_light.py: DR4 counts the light of the companion twice in many of them
LIGHT.index = LIGHT.target.astype(str)
res = {}
for v in BOTH:
    t = pick("resolved", v)
    m = sel.loc[t.name]
    sg, tau = np.where(m.index == m.source_id.astype(str), 1, -1), t.tref.values - 2017.5
    x = sg * (m.ra_diff * np.cos(np.radians(m.dec_primary)) * 3.6e6 + m.pmra_diff * tau + 0.5 * m.acceleration_ra_diff * tau**2)
    y = sg * (m.dec_diff * 3.6e6 + m.pmdec_diff * tau + 0.5 * m.acceleration_dec_diff * tau**2)
    res[v] = E.offsets(t, x.values, y.values).assign(g=m.g.values, dg4=m.dg.values, blended=LIGHT.blended.loc[t.name].values, dg=np.where(LIGHT.blended, m.dg.abs().reindex(LIGHT.index), LIGHT.dg_total)[LIGHT.index.get_indexer(t.name)], dgf=lambda q: -2.5 * np.log10(q.f.astype(float)))
r = res[V]
say(f"% resolved: {len(r)} pairs, median |dpos| (nearer quadrant) {r.dpos.median():.2f}; wrong quadrant {r.mirror.sum()}, their dG in DR4 {sorted(r.dg4[r.mirror].round(2))}, without clean DR4 magnitudes {(r.mirror & r.blended).sum()}")
a = r[~r.mirror]
dr = 100 * a.drho / a.rho_t
say(f"%   right side: {len(a)}, median |dpos| {a.dpos.median():.2f}, robust drho/rho {rob(dr):.2f} %, robust dPA {rob(a.dpa):.2f}, rms ddG {np.sqrt(((a.dgf - a.dg)[~a.blended]**2).mean()):.3f} of {(~a.blended).sum()} with clean magnitudes, against DR4 as published {np.sqrt(((a.dgf - a.dg4)**2).mean()):.2f}")
for lab, k in ((r"$\Delta G < 1$  ", a.dg < 1), (r"$\Delta G = 1$--2", a.dg.between(1, 2)), (r"$\Delta G \ge 2$", a.dg >= 2), (r"$G < 11$         ", a.g < 11), (r"$G \ge 11$       ", a.g >= 11)):
    q = a[k]
    d = 100 * q.drho / q.rho_t
    say(f"  {lab} & {len(q)} & {q.dpos.median():.2f} & ${d.median():+.2f}$ ({rob(d):.2f}) & {rob(q.dpa):.2f} & {np.sqrt(((q.dgf - q.dg)[~q.blended]**2).mean()):.3f} \\\\")
fig, ax = plt.subplots(1, 3, figsize=(TW, 2.35))
col = np.where(a.g < 11, "C0", "C1")
for x, y in zip(ax[:2], (dr, a.dpa)):
    x.scatter(a.dg, y, s=12, c=col)
ax[2].scatter(a.dg4, a.dgf, s=12, facecolors="none", edgecolors="0.6", lw=0.7, label="DR4 as published")
ax[2].scatter(a.dg[~a.blended], a.dgf[~a.blended], s=12, c=col[~a.blended.to_numpy()], label="from the total light")
ax[2].legend(loc="upper left", frameon=False)
for x in ax:
    x.set_xlabel("$\\Delta G$ (Gaia)")
ax[0].axhline(0, color="k", lw=0.6)
ax[1].axhline(0, color="k", lw=0.6)
ax[2].plot([0, 3.2], [0, 3.2], "k--", lw=1)
ax[0].set_ylabel("$\\Delta\\rho/\\rho$ [%]")
ax[1].set_ylabel("$\\Delta$PA [deg]")
ax[2].set_ylabel("$\\Delta G = -2.5 \\log f$ (images)")
ax[0].plot([], [], "o", color="C0", label="$G < 11$")
ax[0].plot([], [], "o", color="C1", label="$G \\geq 11$")
ax[0].legend(loc="upper right", frameon=False)
fig.tight_layout()
if CLEAN:
    fig.savefig(ROOT / "paper/figs/resolved_calib.pdf")

# --- injections and red binaries ------------------------------------------------------------------------------------
FAR = 0.03
halves = [h for h in "ab" if (E.FITS / f"inject_{h}" / V / "quad").exists()]
m = E.sample()
N, I = [], []
for h in halves:
    q = E.load(f"inject_{h}")
    tr = Table.read(E.FITS / f"inject_{h}/truth.ecsv").to_pandas().set_index("name").loc[q.name]
    I.append(E.offsets(q, tr.dra.values, tr.ddec.values).assign(ft=tr.f.values, inj=tr.rho.values, host=tr.host.astype(str).values))
for h in "ab":
    if (E.FITS / f"nulls_{h}" / V / "quad").exists():
        N.append(E.load(f"nulls_{h}").assign(host=lambda x: x["name"]))
n, i = pd.concat(N), pd.concat(I)
for q in (n, i):
    q["g"], q["c"] = q.host.map(m.g), q.host.map(m.bp_rp)
    q["gb"], q["faint"] = np.digitize(q.g, [10, 11, 11.6, 12.4]), q.f < 0.1
n, i = n[n.c < 1.7], i[i.c < 1.7]
i["placed"] = (i.dpos < 0.3 * i.inj) & (np.abs(np.log(i.f / i.ft)) < 0.5)
for v in BOTH:
    p, q = n[n.v == v], i[i.v == v].copy()
    thr = {(k, z): np.quantile(np.where(c.faint == z, c.gain, 0), 1 - FAR / 2) for k, c in p.groupby("gb") for z in (False, True)}
    q["det"] = q.gain > [thr[k] for k in zip(q.gb, q.faint)]
    q["good"] = q.det & q.placed
    say(f"% injections, {v}: {len(q)} into {len(p)} nulls of normal colour, thresholds at {FAR:.0%} false alarms; detected {q.det.mean():.2f}, detected and placed right {q.good.mean():.3f}")
    say("%   thresholds (G bin, f<0.1):", {k: round(float(x), 2) for k, x in thr.items()})
    if v == V:
        say("% injection table: percentage detected and right (median |drho| of these)")
        for rho in sorted(q.inj.unique()):
            say(f"  {rho:.0f} & " + " & ".join(f"{100 * k.good.mean():.0f}" + (f" ({k.drho[k.good].abs().median():.1f})" if k.good.sum() > 2 else "") for f in sorted(q.ft.unique()) for k in [q[(q.inj == rho) & (q.ft == f)]]) + r" \\")
        say("%   per cell:", q.groupby(["inj", "ft"]).size().describe()[["min", "50%", "max"]].to_dict())
        keep = q
    for lo, hi in ((6, 11), (11, 11.6), (11.6, 13)):
        k = q[q.g.between(lo, hi)]
        say(f"%   G {lo}-{hi}: {k.good.mean():.2f} of {len(k)}")
fig, ax = plt.subplots(1, 2, figsize=(TW, 2.5))
for f, c, mk in zip(sorted(keep.ft.unique()), plt.cm.viridis(np.linspace(0, 0.9, 6)), "osD^vP"):
    q = keep[keep.ft == f].groupby("inj").good
    y, k = q.mean(), q.size()
    ax[0].errorbar(y.index * np.exp(0.012 * (f - 0.3)), y, yerr=np.sqrt(np.clip(y * (1 - y), 0.02, None) / k), marker=mk, ms=4, lw=1, color=c, label=f"f = {f:g}")
ax[0].set_xscale("log")
ax[0].set_xticks([25, 35, 50, 75, 110, 160], ["25", "35", "50", "75", "110", "160"])
ax[0].minorticks_off()
ax[0].set(ylim=(-0.05, 1.05), xlabel="injected $\\rho$ [mas]", ylabel="detected and placed correctly")
ax[0].legend(ncol=2, loc="lower right")
P = {str(k): p for t in ("calib_targets", "faint_orb6") for k, p in zip(*(Table.read(ROOT / f"data/{t}.ecsv")[c] for c in ("source_id", "P")))}
for lab, k, c in (("ORB6 calibration ($G$ 6–9.4)", True, "C0"), ("red ORB6 pairs ($G$ 9–12.2)", False, "C3")):
    q = orb[V][orb[V].name.isin(b.index) == k]
    q = q[[" ".join(str(x).split()) != "HU 1320" for x in q.orb6]]
    for j, (_, x) in enumerate(q.iterrows()):
        ax[1].plot(P[x["name"]], 100 * x.drho / x.rho_t, "o", ms=5, color=c, mfc=c if x.chi2_orb6track < x.chi2 else "white", label=lab if j == 0 else None)
ax[1].plot([], [], "o", color="0.5", mfc="0.5", label="ORB6 track fits better than our model")
ax[1].plot([], [], "o", color="0.5", mfc="white", label="our model fits better")
ax[1].set_xscale("log")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].axvline(20, color="0.6", ls=":", lw=1)
ax[1].set_xticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
ax[1].set(xlabel="ORB6 period [yr]", ylabel="$\\Delta\\rho/\\rho$ [%]")
ax[1].legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
fig.tight_layout()
if CLEAN:
    fig.savefig(ROOT / "paper/figs/faint_validation.pdf")

# --- false pairs, v1 against v2 -------------------------------------------------------------------------------------
full = pd.concat([E.load(f"nulls_{h}") for h in "ab" if (E.FITS / f"nulls_{h}" / V / "quad").exists()])
k = m.loc[full.name]
full = full.assign(g=k.g.values, c=k.bp_rp.values, kind=k.kind.values, high=k.hamp_rel.values >= 1)
say("% nulls: n; median reduced chi2 of a single star; 90th percentile of the gain; share with f>0.2 and rho>20; median f")
for lab, s in (("low RUWE", (full.kind == "lowruwe") & (full.c < 1.7)), ("NSS", (full.kind == "nss") & (full.c < 1.7)), ("all G<11", (full.g < 11) & (full.c < 1.7)),
               ("all G 11-11.6", full.g.between(11, 11.6) & (full.c < 1.7)), ("all G>11.6", (full.g > 11.6) & (full.c < 1.7)), ("red 1.7-2.5", full.c.between(1.7, 2.5)), ("red >2.5", full.c > 2.5)):
    for v in BOTH:
        q = full[s & (full.v == v)]
        if len(q):
            say(f"%   {lab:14s} {v:9s} {len(q):4d}  {q.chi1.median():.2f}  {q.gain.quantile(0.9):.2f}  {100 * ((q.f > 0.2) & (q.rho > 20)).mean():.1f} %  {q.f.median():.2f}  main-range pairs (40-250 mas, gain > 3): {((q.gain > 3) & q.rho.between(40, 250)).sum()}")
out.close()
