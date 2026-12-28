"""Do the cuts on single windows (joint_fit.py --g) make the exclusion of whole stars (qvalue.BAD_MAX) unnecessary, and what do they change?

    uv run scripts/window_eval.py      # after lsf_v2.py run SET [--clean] --variants gvrc, see SETS

Thresholds on the gain per window come from the nulls with few affected windows (nulls_a, nulls_b), per G bin and for f < 0.1 or not, as in paper_v2.py. The stars
with > 5 % affected windows (selections/flagged_v2.ecsv) should then give as many false alarms, and find as many injected companions. Fits with `gvr` replace missing ones
with `gvrc`: the two differ only for BP-RP > 1.7, which is left out here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import lsf_v2_eval as E  # noqa: E402

ROOT, FITS = E.ROOT, E.FITS
SETS = {"clean": "fits_clean", "old": "fits"}
GB, FAR, RED = [10, 11, 11.6, 12.4], 0.03, 1.7
rng = np.random.default_rng(4)


def load(name, cuts):
    """one row per star, model chosen as in the catalogue"""
    base, rows = FITS.with_name(SETS[cuts]) / name, {}
    for v in ("gvr", "gvrc"):
        for f in (base / v / "lin").glob("*_joint.ecsv"):
            if (q := base / v / "quad" / f.name).exists():
                a, b = E.read(f), E.read(q)
                rows[f.name.removesuffix("_joint.ecsv")] = b if (a["chi2"] - b["chi2"]) / a["n_win"] > 0.5 else a
    t = pd.DataFrame.from_dict(rows, orient="index")
    if len(t):
        t = t.assign(gain=(t.chi2_single - t.chi2) / t.n_win, chi1=t.chi2_single / t.dof, chi=t.chi2 / t.dof, faint=t.f < 0.1)
        if "chi2_alt" in t:
            t["alt"] = (t.chi2_alt - t.chi2) / t.n_win
    return t


def stars():
    s = pd.concat([Table.read(ROOT / f"selections/{n}.ecsv").to_pandas() for n in ("nulls_v2", "flagged_v2")])
    g = pd.concat([pd.read_parquet(ROOT / f"data/{x}/gates.parquet") for x in ("xmatch", "xmatch_control")]).drop_duplicates("source_id").set_index("source_id")
    s["bad_frac"] = s.source_id.map(g.n_bad / g.n_win)
    r = pd.concat([pd.read_parquet(ROOT / f"data/{x}/resolved_pair.parquet", columns=["target", "separation"]) for x in ("xmatch", "xmatch_control")])
    s["neighbour"] = s.source_id.map(r.groupby("target").separation.min()).fillna(np.inf)
    s.index = s.source_id.astype(str)
    return s[~s.index.duplicated()]


def with_stars(t, s, truth=None):
    host = t.index if truth is None else truth.host.astype(str).reindex(t.index)
    t = t.assign(host=np.asarray(host))
    for c in ("g", "bp_rp", "kind", "bad_frac", "hamp_rel", "neighbour"):
        t[c] = s[c].reindex(t.host).to_numpy()
    t["gb"] = np.digitize(t.g, GB)
    if truth is not None:
        r = truth.loc[t.index]
        t = E.offsets(t, r.dra.values, r.ddec.values).assign(ft=r.f.values, inj=r.rho.values)
        same = np.hypot(t["dra*"] - r.dra, t.ddec - r.ddec)
        t["ok"] = (t.dpos < 0.3 * t.inj) & (np.abs(np.log(t.f / t.ft)) < 0.5)
        t["placed"] = same < 0.3 * t.inj
        if "alt_dra*" in t:
            d = np.minimum(np.hypot(t["alt_dra*"] - r.dra, t.alt_ddec - r.ddec), np.hypot(t["alt_dra*"] + r.dra, t.alt_ddec + r.ddec))
            t["alt_ok"] = (d < 0.3 * t.inj) & (np.abs(np.log(t.alt_f / t.ft)) < 0.5)
    return t[t.bp_rp < RED]


def truth(name, cuts):
    return Table.read(FITS.with_name(SETS[cuts]) / name / "truth.ecsv").to_pandas().set_index("name")


def pct(x):
    x = np.asarray(x, float)
    return f"{100 * x.mean():.1f} ({100 * np.sqrt(max(x.mean() * (1 - x.mean()), 1 / len(x)) / len(x)):.1f})" if len(x) else ""


def main():
    s = stars()
    ref = pd.concat([with_stars(load(n, "old"), s) for n in ("nulls_a", "nulls_b")])
    ref = ref[ref.g < 13.1]
    thr = {(k, z): np.quantile(np.where(c.faint == z, c.gain, 0), 1 - FAR / 2) for k, c in ref.groupby("gb") for z in (False, True)}
    alarm = lambda t: t.gain > [thr[k] for k in zip(t.gb, t.faint)]  # noqa: E731
    sets = {"reference": ref} | {f"> 5 %, {c} cuts": with_stars(t, s) for c in SETS if len(t := load("nulls_flagged", c))}
    print("NULLS: false alarms at the thresholds of the reference sample [%]; reduced chi2 of one star; gain")
    cells = {"all": lambda t: t.g > 0, "NSS": lambda t: t.kind == "nss", "low RUWE": lambda t: t.kind == "lowruwe", "G < 11": lambda t: t.g < 11, "G 11-11.6": lambda t: t.g.between(11, 11.6), "G > 11.6": lambda t: t.g > 11.6,
             "affected 5-10 %": lambda t: t.bad_frac.between(0.05, 0.1), "affected 10-20 %": lambda t: t.bad_frac.between(0.1, 0.2), "affected > 20 %": lambda t: t.bad_frac > 0.2,
             "no neighbour": lambda t: t.neighbour == np.inf, "neighbour 2-4 as": lambda t: t.neighbour.between(2000, 4001), "neighbour < 2 as": lambda t: t.neighbour < 2000, "none < 2 as": lambda t: t.neighbour >= 2000}
    for c, m in cells.items():
        for n, t in sets.items():
            t = t[m(t)]
            if len(t):
                print(f"  {c:17s} {n:18s} n {len(t):4d}  false {pct(alarm(t)):12s} at 40-250 mas {pct(alarm(t) & t.rho.between(40, 250)):12s} chi2 {t.chi1.median():.2f}  "
                      f"gain median {t.gain.median():.3f}  90 % {t.gain.quantile(.9):.2f}  max {t.gain.max():.1f}")
    print("\nINJECTIONS: detected and right [%] at the same thresholds")
    inj = {"reference": pd.concat([with_stars(load(n, "old"), s, truth(n, "old")) for n in ("inject_a", "inject_b")])}
    t = load("inject_flagged", "clean")
    if len(t):
        inj["> 5 %, clean cuts"] = with_stars(t, s, truth("inject_flagged", "clean"))
    cells = {"all": lambda t: t.g > 0, "f < 0.1": lambda t: t.ft < 0.1, "f > 0.1": lambda t: t.ft > 0.1, "rho < 40": lambda t: t.inj < 40, "rho 50-75": lambda t: t.inj.between(40, 80), "rho > 100": lambda t: t.inj > 100,
             "G < 11": lambda t: t.g < 11, "G 11-11.6": lambda t: t.g.between(11, 11.6), "G > 11.6": lambda t: t.g > 11.6}
    for c, m in cells.items():
        for n, t in inj.items():
            t = t[m(t)]
            ok = alarm(t) & t.ok
            print(f"  {c:12s} {n:18s} n {len(t):4d}  right {pct(ok):12s}  |dpos| of these {t.dpos[ok].median():.2f}  90 % {t.dpos[ok].quantile(.9):.2f}")
    soar()
    if not (FITS.with_name(SETS["clean"]) / "inject_b/truth.ecsv").exists():
        return
    print("\nSAME STARS, 0-5 % affected windows, old and clean cuts")
    pair = {n: [with_stars(load(n, c), s, truth(n, c) if n.startswith("inj") else None) for c in SETS] for n in ("nulls_a", "nulls_b", "inject_a", "inject_b")}
    for kind in ("nulls", "inject"):
        new, old = (pd.concat([pair[f"{kind}_{h}"][i] for h in "ab"]) for i in (0, 1))
        i = new.index.intersection(old.index)
        i = i[(new.n_win[i] != old.n_win[i])]
        for lab, j in (("1-20 windows lost", i[(old.n_win - new.n_win)[i] <= 20]), ("> 20 lost", i[(old.n_win - new.n_win)[i] > 20])):
            a, b = old.loc[j], new.loc[j]
            x = f"  {kind:7s}{lab:18s} n {len(j):4d}  chi2 of one star {a.chi1.median():.3f} -> {b.chi1.median():.3f}  false/found {pct(alarm(a) & a.get('ok', True)):12s} -> {pct(alarm(b) & b.get('ok', True)):12s}"
            print(x + (f"  |dpos| {a.dpos[a.ok & b.ok].median():.2f} -> {b.dpos[a.ok & b.ok].median():.2f}" if kind == "inject" else f"  gain 90 % {a.gain.quantile(.9):.3f} -> {b.gain.quantile(.9):.3f}"))
    alternatives(pd.concat([*(pair[f"inject_{h}"][0] for h in "ab"), *([inj["> 5 %, clean cuts"]] if "> 5 %, clean cuts" in inj else [])]), alarm)


def soar():
    r = Table.read(ROOT / "selections/soar.ecsv").to_pandas()
    r.index = r.source_id.astype(str)
    o = {}
    for c in SETS:
        t = load("soar", c)
        if not len(t):
            return
        k = r.loc[t.index]
        x, y = k.rho_mas * np.sin(np.radians(k.PA)), k.rho_mas * np.cos(np.radians(k.PA))
        tau = k.Epoch - t.tref
        acc = [t[a].fillna(0) if a in t else 0 for a in ("acc_ra*", "acc_dec")]
        px, py = t["dra*"] + t["mu_ra*"] * tau + acc[0] * tau**2 / 2, t.ddec + t.mu_dec * tau + acc[1] * tau**2 / 2
        o[c] = t.assign(res=np.minimum(np.hypot(px - x, py - y), np.hypot(px + x, py + y)))
    a, b = o["old"], o["clean"]
    i = a.index.intersection(b.index)
    a, b = a.loc[i], b.loc[i]
    moved = np.minimum(np.hypot(a["dra*"] - b["dra*"], a.ddec - b.ddec), np.hypot(a["dra*"] + b["dra*"], a.ddec + b.ddec))
    print(f"\nSOAR: {len(i)} pairs with affected windows. Median residual {a.res.median():.2f} -> {b.res.median():.2f}, within 20 mas {(a.res < 20).sum()} -> {(b.res < 20).sum()}; "
          f"closer with the clean cuts {(b.res < a.res).sum()}; reduced chi2 {a.chi.median():.2f} -> {b.chi.median():.2f}; median shift {moved.median():.2f}")
    j = moved > 1
    print(f"  the {j.sum()} that move by > 1 mas: residual {a.res[j].median():.2f} -> {b.res[j].median():.2f}, closer {(b.res < a.res)[j].sum()}")


def alternatives(t, alarm):
    t = t[alarm(t)]
    print(f"\nALTERNATIVES: {len(t)} detected injections, {t.alt.notna().sum()} with an alternative")
    for lab, q in (("f_true < 0.1", t[t.ft < 0.1]), ("f_true > 0.1", t[t.ft > 0.1])):
        w = q[~q.ok]
        print(f"  {lab}: {len(q)}, wrong {len(w)}; of the wrong ones the alternative is right for {int(w.alt_ok.sum())}")
        e = [0, 0.02, 0.05, 0.1, 0.3, 1, 3, np.inf]
        b = pd.cut(q.alt, e, right=False).cat.add_categories("none").fillna("none")
        print(q.groupby(b, observed=False).agg(n=("ok", "size"), wrong=("ok", lambda x: int((~x).sum())), alt_right=("alt_ok", lambda x: int((x & ~q.ok[x.index]).sum())), dpos_ok=("dpos", lambda x: round(x[q.ok[x.index]].median(), 2))).to_string())


if __name__ == "__main__":
    main()
