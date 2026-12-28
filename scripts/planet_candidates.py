"""Luminous companions among the DR4 exoplanet candidates: numbers, table and figures of Sect. sec:planets of the paper.

    uv run scripts/planet_candidates.py            # local files -> data/planet_candidates/{numbers.json,candidates.ecsv}, paper/figs/{candidates,candidate_example}.pdf

Needs the orbit tests of scripts/bright_candidates.py (G < 13; candidates, nulls, pairs) and scripts/faint_orbit_test.py (G > 13; run, --nulls, --pairs), and selections/spectroscopy.ecsv (verdicts from
spectra: Petigura+2026, Stefansson+2025, Kalinowski+2026).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from faint_orbit_test import expected_axis, luminous, pair_mass, projected_size, sky_max  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D, F, B = ROOT / "data/planet_candidates", ROOT / "data/faint", ROOT / "data/bright"
TW, CW = 6.69, 3.46
BLUE, ORANGE, GREY = "#176595", "#bd5000", "#8a8a8a"
RED = 1.7  # BP-RP: the colour terms per CCD start here
SIZES = [12, 16, 20, 30, 45, 80, 2000]
LEAST = 16  # mas: three quarters of the pairs are found from here on
EXAMPLE = 610387184306604160
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
NUM = {}


def tab(p):
    return Table.read(p).to_pandas()


def load():
    """Candidates, nulls and injected pairs of both samples with the same columns."""
    from faint_split import nulls
    ren = dict(smax="size"); orb = tab(F / "orbits.ecsv").set_index("source_id"); cat = pd.concat([tab(B / "candidates.ecsv").drop(columns="tile"), tab(F / "candidates.ecsv")[["source_id", "g", "bp_rp", "ra", "dec", "b", "parallax", "ruwe", "mp", "hamp", "gaia_candidate_id", "origin", "solution_type"]]]).drop_duplicates("source_id").set_index("source_id")
    o = orb.loc[cat.index.intersection(orb.index)]; cat = cat.loc[o.index]; cat["period"], cat["eccentricity"] = o.period, o.eccentricity
    cat["assumed_mass_msun"], cat["wd_candidate"] = pair_mass(cat.g, cat.parallax, cat.bp_rp)
    axis = expected_axis(cat.assumed_mass_msun, cat.parallax, cat.period)
    cat["expected"] = projected_size(axis, o.eccentricity, o.tia, o.tib, o.tif, o.tig)
    c = pd.concat([tab(B / "orbit_candidates.ecsv").assign(sample="bright"), tab(F / "orbit_test.ecsv").rename(columns=ren).assign(sample="faint")]); c = c[c.gain.notna()][["source_id", "sample", "gain", "size", "f", "rank"]].merge(cat.reset_index(), on="source_id")
    bad = set(nulls().query("confirmed").id); fn = tab(F / "orbit_test_nulls.ecsv").rename(columns=ren).assign(sample="faint"); fp = tab(F / "orbit_test_pairs.ecsv").rename(columns=ren).assign(sample="faint"); fn, fp = (x[~x.source_id.isin(bad)].copy() for x in (fn, fp))
    n = pd.concat([tab(B / "orbit_nulls.ecsv").assign(sample="bright"), fn]); p = pd.concat([tab(B / "orbit_pairs.ecsv").assign(sample="bright"), fp]); n, p = n[n.gain.notna()].copy(), p[p.gain.notna()].copy()
    # Older scans stored apastron. Nulls inherit the donor's prediction. Injections were scaled on the sky.
    n["expected"] = n.orbit_of.map(cat.expected)
    p["expected"] = p.size_true
    for x in (c, n, p):
        x["hit"] = luminous(x.gain, x["rank"], x["size"], x.expected); x["red"] = x.bp_rp > RED; x["bin"] = pd.cut(x.expected, SIZES)
    return c.reset_index(drop=True), n, p


def share(c, n, p, draws=6000, seed=0):
    """Fraction of luminous pairs in c, corrected for false alarms (n) and completeness (p) per bin of separation: median, 16 and 84 %. Counting errors only."""
    rng = np.random.default_rng(seed); q = lambda k, m: rng.beta(k + 0.5, m - k + 0.5, draws); fa = q(n.hit.sum(), len(n)); t, w = np.zeros(draws), 0
    for b, x in c.groupby("bin", observed=True):
        y = p[p.bin == b]
        if len(y) < 5:  # wider than any injected pair: as the widest bin
            y = p[p.bin == p.bin.cat.categories[-2]]
        t += len(x) * (q(x.hit.sum(), len(x)) - fa) / (q(y.hit.sum(), len(y)) - fa); w += len(x)
    return [len(c), int(c.hit.sum()), *(100 * np.percentile(t / w, [50, 16, 84]))]


def offsets(c):
    """Brightness above the median of the candidates of the same colour that show no companion though the test would find one."""
    c["mg"] = c.g + 5 * np.log10(c.parallax) - 10; k = (c.bp_rp > 0.75) & (c.mg > 3.5) & (c.expected > LEAST); c["cb"] = (c.bp_rp / 0.1).round(); s = c[k & ~c.hit & (c.gain < 0.1)]; med = s.groupby("cb").mg.median()[s.groupby("cb").size() >= 8]; c["offset"] = np.where(k, c.cb.map(med) - c.mg, np.nan)


def white_dwarf(q, r):
    """Compare the scaled DR4 orbit with unconstrained image orbits for a WD pair candidate."""
    from scipy.optimize import minimize, minimize_scalar
    import fit_1d as F1
    windows = F1.read(F / f"candidates/{q.source_id}.parquet", q.g, q.bp_rp)
    lib = F1.LSF1D()
    s = F1.Star(windows, lib)
    P, e = r.period / 365.25, min(r.eccentricity, 0.95)
    ti = (r.tia, r.tib, r.tif, r.tig)
    x, y = F1.kepler(P, e, r.t_periastron / 365.25, s.wt)
    w = ((r.tib*x + r.tig*y)*s.wS + (r.tia*x + r.tif*y)*s.wC) / sky_max(e, *ti)
    def chi(v):
        return s.windows(v[0] * w, v[1])[0]
    fits = [minimize(chi, [sign*q["size"], 0.95], method="Nelder-Mead", bounds=[(-250, 250), (0.02, 1)]) for sign in (-1, 1)]
    best = min(fits, key=lambda fit: fit.fun)
    equal = minimize_scalar(lambda k: chi((k, 1.0)), bounds=(0, 250), method="bounded")
    if not best.success or not equal.success:
        raise RuntimeError("White dwarf fit did not converge")
    def free(star):
        fit = F1.orbit(star, np.random.default_rng(0))
        d = F1.row(star, "orbit", fit)
        d["size"] = sky_max(d["e"], *fit[1][3:7])
        return d

    # Alternate whole transits so both subsets span the mission.
    transit = np.unique(windows["tid"], return_inverse=True)[1]
    halves = [free(F1.Star({k: v[transit % 2 == i] for k, v in windows.items()}, lib)) for i in (0, 1)]
    return dict(source_id=int(q.source_id), expected=q.expected, period_dr4_yr=P,
                size=abs(best.x[0]), f=best.x[1], delta_equal=equal.fun-best.fun,
                chi2=best.fun, dof=s.dof-2, free=free(s), alternating_transits=halves)


def white_dwarfs(c):
    """Count all CMD-selected candidates, then follow up the high flux ratio 1-D detections."""
    w = c[c.wd_candidate]
    wide = w.expected > LEAST
    orbits = tab(F / "orbits.ecsv").set_index("source_id")
    follow = w[w.hit & (w.f > 0.2) & (w["sample"] == "faint")]
    NUM["white_dwarfs"] = dict(tested=len(w), flagged=int(w.hit.sum()), tested_wide=int(wide.sum()),
                               flagged_wide=int((wide & w.hit).sum()), flagged_at_floor=int((w.hit & (w.f == 0.2)).sum()),
                               fits={q.gaia_candidate_id: white_dwarf(q, orbits.loc[q.source_id]) for _, q in follow.iterrows()})


def numbers(c, n, p):
    A = c[c.expected > LEAST]; sel = lambda x, s, r: x[(x["sample"] == s) & (x.red == r)]; g17 = lambda x: x[x.g < 17]
    for s in ("bright", "faint"):
        for r in (False, True):
            k = f"{s}_{'red' if r else 'blue'}"; N, P = sel(n, s, r), sel(p, s, r)
            if s == "faint" and not r:
                N, P = sel(n, s, True), sel(p, s, True)  # injected into red stars only; the LSF is better for the others
            NUM[f"null_{k}"] = [int(N.hit.sum()), len(N)]; NUM[f"complete_{k}"] = {str(b): round(float(x.hit.mean()), 2) for b, x in P.groupby("bin", observed=True)}
            x = sel(A, s, r); x = g17(x) if s == "faint" else x; NUM[f"share_{k}"] = share(x, N, P); NUM[f"share_{k}_size"] = {str(b): share(y, N, P) for b, y in sel(c, s, r)[lambda y: y.g < (17 if s == "faint" else 99)].groupby("bin", observed=True)}
            NUM[f"share_{k}_origin"] = {o: share(y, N, P) for o, y in x.groupby("origin") if len(y) > 25}
    a = c[c.hit]; NUM["tested"], NUM["flagged"], NUM["flagged_red"] = len(c), len(a), int(a.red.sum()); NUM["tested_wide"] = len(A); r = np.log(a["size"]); e = np.log(a.expected)
    # sizes: only the first two conditions, since the third one uses the size
    h = c[(c["rank"] <= 0.17) & (c.gain > 0.25) & c.red]; x, y = np.log(h["size"]), np.log(h.expected); rng = np.random.default_rng(0); rob = lambda z: 1.4826 * np.median(np.abs(z - np.median(z)))
    NUM["size"] = dict(n=len(h), rank_corr=float(x.corr(y, method="spearman")), ratio=float(np.exp((x - y).median())), scatter=float(rob(x - y)), scatter_shuffled=float(np.mean([rob(x.to_numpy() - rng.permutation(y.to_numpy())) for _ in range(200)])))
    for k in (False, True):
        o = A[(A.red == k) & A.offset.notna()]; NUM[f"offset_{'red' if k else 'blue'}"] = dict(hit=float(o[o.hit].offset.median()), n_hit=int(o.hit.sum()), rest=float(o[~o.hit].offset.median()), n_rest=int((~o.hit).sum()))
    t = tab(ROOT / "selections/spectroscopy.ecsv"); t = t[~((t.source_id == 637329067477530368) & (t.reference == "Petigura2026"))].drop_duplicates("source_id"); t = t.merge(c, on="source_id"); NUM["spectroscopy"] = {}
    for v, x in t.groupby("verdict"):
        w = x[x.expected > LEAST]; NUM["spectroscopy"][v] = dict(tested=len(x), hit=int(x.hit.sum()), gain=int((x.gain > 0.25).sum()), wide=len(w), wide_hit=int(w.hit.sum()), wide_gain=int((w.gain > 0.25).sum()))
    show = t[(t.verdict != "single") | (t.gain > 0.1)].sort_values(["verdict", "expected"])
    print(show[["source_id", "reference", "verdict", "note", "g", "bp_rp", "expected", "gain", "size", "f", "rank", "hit"]].round(2).to_string(index=False))
    NUM["variants"] = {}
    for lab, kw in {"adopted": {}, "gain > 0.5": dict(g=0.5), "gain > 0.15": dict(g=0.15), "size within 1.3": dict(t=1.3), "size within 2": dict(t=2.0), "expected size x 0.85": dict(m=0.85), "expected size x 1.15": dict(m=1.15)}.items():
        v = []
        for x, m in ((c, kw.get("m", 1)), (n, kw.get("m", 1)), (p, 1)):
            x = x.copy(); x["expected"] = x.expected * m; x["hit"] = (x["rank"] <= 0.17) & (x.gain > kw.get("g", 0.25)) & (np.abs(np.log(x["size"] / x.expected)) < np.log(kw.get("t", 1.5))); x["bin"] = pd.cut(x.expected, SIZES); v.append(x)
        x, y, z = v; x = x[x.expected > LEAST]; NUM["variants"][lab] = {k: [round(q, 1) for q in share(sel(x, s, r)[lambda q: q.g < (17 if s == "faint" else 99)], sel(y, s, r), sel(z, s, r))[2:]] for k, s, r in (("bright_blue", "bright", False), ("bright_red", "bright", True), ("faint_red", "faint", True))}


def figure(c, n, p):
    fig, ax = plt.subplots(2, 2, figsize=(TW, 4.9)); ax = ax.ravel(); h = c[(c["rank"] <= 0.17) & (c.gain > 0.25)]; rng = np.random.default_rng(1)
    for k, col, lab in ((False, BLUE, r"$G_\mathrm{BP}-G_\mathrm{RP}<1.7$"), (True, ORANGE, r"$G_\mathrm{BP}-G_\mathrm{RP}>1.7$")):
        x = h[h.red == k]; ax[0].plot(x.expected, x["size"] * np.exp(rng.uniform(-0.03, 0.03, len(x))), "o", ms=2.2, mew=0, alpha=0.6, color=col, label=lab)
    e = np.array([6, 300]); ax[0].plot(e, e, "k-", lw=0.8); ax[0].fill_between(e, e / 1.5, e * 1.5, color=GREY, alpha=0.2, lw=0); ax[0].set(xscale="log", yscale="log", xlim=(7, 200), ylim=(7, 200), xlabel="Expected maximum projected separation [mas]", ylabel="Fitted maximum separation [mas]"); ax[0].legend(loc="lower right", frameon=False, markerscale=1.8)
    sel = lambda x, s, r: x[(x["sample"] == s) & (x.red == r)]; mid = lambda b: np.sqrt(b.left * min(b.right, 160))
    for s, r, col, mk, lab in (("faint", True, ORANGE, "s", "red, $G=13$\u201317"), ("bright", True, "#e8a060", "D", "red, $G<13$"), ("bright", False, BLUE, "o", "bluer, $G<13$")):
        x = sel(c, s, r); x = x[x.g < 17]; v = [(mid(b), *share(y, sel(n, s, r), sel(p, s, r))) for b, y in x.groupby("bin", observed=True) if b.left >= LEAST and len(y) > 8]; v = np.array(v); ax[1].errorbar(v[:, 0] * {"s": 1, "D": 1.05, "o": 1}[mk], v[:, 3], [np.clip(v[:, 3] - v[:, 4], 0, None), np.clip(v[:, 5] - v[:, 3], 0, None)], fmt=mk, ms=4, color=col, lw=1, capsize=2, label=lab)
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set(xscale="log", xlabel="Expected maximum projected separation [mas]", ylabel="Luminous pairs [%]", ylim=(-5, 80)); ax[1].set_xticks([20, 30, 50, 100], ["20", "30", "50", "100"]); ax[1].minorticks_off(); ax[1].legend(frameon=False, loc="upper right")
    x = c[(c.expected > LEAST) & (c.g < 17)]; e = [0.3, 0.7, 0.9, 1.1, 1.4, 1.7, 2.1, 2.5, 3.0, 3.6, 5.5]
    for lo, hi in zip(e[:-1], e[1:]):
        q = x[(x.bp_rp >= lo) & (x.bp_rp < hi)]; r = lo >= RED; v = share(q, n[n.red == r], p[p.red == r]); ax[2].bar((lo + hi) / 2, v[2], width=hi - lo - 0.02, color=ORANGE if r else BLUE, alpha=0.75, lw=0); ax[2].errorbar((lo + hi) / 2, v[2], [[v[2] - v[3]], [v[4] - v[2]]], color="k", lw=0.8, capsize=2); ax[2].text((lo + hi) / 2, max(v[4], 0) + 1.5, f"{v[0]}", ha="center", fontsize=5.2, color="0.3", rotation=0 if r else 90, va="bottom"); NUM.setdefault("by_colour", {})[f"{lo}-{hi}"] = v
    ax[2].axhline(0, color="k", lw=0.5); ax[2].set(xlabel=r"$G_\mathrm{BP}-G_\mathrm{RP}$", ylabel="Luminous pairs [%]", ylim=(-3, 75))
    b = np.arange(-1.2, 1.81, 0.1)
    for k, ls, lab in ((True, "-", "flagged"), (False, "--", "not flagged")):
        for r, col in ((True, ORANGE), (False, BLUE)):
            q = x[(x.hit == k) & (x.red == r)].offset.dropna(); ax[3].hist(q, b, weights=np.full(len(q), 1 / max(len(q), 1)), histtype="step", color=col, ls=ls, lw=1.2, label=f"{'red' if r else 'bluer'}, {lab} ({len(q)})")
    ax[3].axvline(0, color="k", lw=0.5); ax[3].axvline(0.75, color="k", lw=0.5, ls=":"); ax[3].set(xlabel="Brightness above the reference sequence [mag]", ylabel="Fraction per 0.1 mag"); ax[3].set_xlim(-1.1, 2.9); ax[3].set_xticks([-1, 0, 1, 2]); ax[3].legend(frameon=False, loc="upper right", fontsize=6)
    for a, l in zip(ax, "abcd"):
        a.text(0.03, 0.91, f"({l})", transform=a.transAxes, weight="bold")
    fig.tight_layout(); fig.savefig(ROOT / "paper/figs/candidates.pdf"); plt.close(fig)


def example():
    """One spectroscopic binary: separation along scan per transit against Gaia's orbit, and the gain for turned and shifted orbits."""
    import fit_1d as F1
    import pyarrow.parquet as pq
    from lsf_1d import LSF1D, rows_to_windows
    r = tab(F / "orbits.ecsv").set_index("source_id").loc[EXAMPLE]; q = tab(F / "candidates.ecsv").set_index("source_id").loc[EXAMPLE]; s = F1.Star(rows_to_windows(pq.read_table(F / f"candidates/{EXAMPLE}.parquet").to_pylist(), {EXAMPLE: q.g}, {EXAMPLE: q.bp_rp}), LSF1D()); P, e, tp = r.period / 365.25, r.eccentricity, r.t_periastron / 365.25
    size = sky_max(e, r.tia, r.tib, r.tif, r.tig)

    def w(turn=0.0, shift=0.0):
        x, y = F1.kepler(P, e, tp + shift * P, s.t); dd, da = r.tia * x + r.tif * y, r.tib * x + r.tig * y; c, n = np.cos(np.radians(turn)), np.sin(np.radians(turn)); return ((da * c + dd * n) * s.S + (dd * c - da * n) * s.C) / size
    k, f = np.arange(8, 120, 1.0), np.arange(0.3, 1.01, 0.05); gain = lambda v: max((s.single - min(s.chi2(a * v, b).sum(), s.chi2(-a * v, b).sum())) / s.nwin for a in k[::3] for b in f[::3]); g = np.array([[min(s.chi2(a * w(), b).sum(), s.chi2(-a * w(), b).sum()) for b in f] for a in k]); i = np.unravel_index(g.argmin(), g.shape); K, fb = k[i[0]], f[i[1]]
    j = int(np.abs(F1.FG - fb).argmin()); T = s.T[:, :, j]; T = np.minimum(T, T[:, ::-1])[:, F1.NW:]; m = F1.WG[F1.NW:]; best = T.argmin(1); lo, hi = ([m[np.flatnonzero(t <= t.min() + 1)[z]] for t in T] for z in (0, -1)); turn, shift = np.arange(-90, 91, 6), np.arange(-0.5, 0.501, 0.04); NUM["example"] = dict(size=float(K), f=float(fb), gain=float((s.single - g.min()) / s.nwin), n=len(s.t))
    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.2)); pred = np.abs(K * w()); ax[0].errorbar(pred, m[best], [m[best] - lo, np.array(hi) - m[best]], fmt="o", ms=2.8, lw=0.7, color=BLUE); ax[0].plot([0, K], [0, K], "k-", lw=0.8); ax[0].set(xlabel=r"Predicted from the DR4 orbit [mas]", ylabel="Separation along scan [mas]")
    ax[1].plot(turn, [gain(w(turn=a)) for a in turn], "-", color=ORANGE, lw=1.2); ax[1].axvline(0, color="k", lw=0.5, ls=":"); ax[1].set(xlabel="Orbit turned on the sky by [deg]", ylabel="Gain per window", xticks=[-90, -45, 0, 45, 90]); ax[2].plot(shift, [gain(w(shift=a)) for a in shift], "-", color=ORANGE, lw=1.2); ax[2].axvline(0, color="k", lw=0.5, ls=":"); ax[2].set(xlabel="Orbit shifted in phase by", ylabel="Gain per window")
    for a, l in zip(ax, "abc"):
        a.text(0.05, 0.9, f"({l})", transform=a.transAxes, weight="bold")
    ax[1].set_ylim(0); ax[2].set_ylim(0); fig.tight_layout(); fig.savefig(ROOT / "paper/figs/candidate_example.pdf"); plt.close(fig)


def main():
    D.mkdir(parents=True, exist_ok=True)
    c, n, p = load()
    NUM["all_candidates"] = dict(tested=len(c), flagged=int(c.hit.sum()))
    white_dwarfs(c)
    ms = c[~c.wd_candidate].copy()
    offsets(ms)
    numbers(ms, n, p)
    figure(ms, n, p)
    example()
    o = c[["source_id", "gaia_candidate_id", "origin", "ra", "dec", "g", "bp_rp", "parallax", "period", "eccentricity", "wd_candidate", "assumed_mass_msun", "expected", "gain", "size", "f", "rank", "hit"]].sort_values("source_id").rename(columns=dict(hit="luminous"))
    Table.from_pandas(o, index=False).write(D / "candidates.ecsv", overwrite=True)
    (D / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    print(json.dumps(NUM, default=float))


if __name__ == "__main__":
    main()
