"""Compare the pair fits of the experimental LSF variants (scripts/lsf_v2.py) with the released LSF.

    uv run scripts/lsf_v2_eval.py [--clean] [SET ...]

Linear or quadratic model as in the catalogue (quadratic if chi2 drops by > 0.5 per window). gain = chi2 drop from one to two stars per window.
Errors are the scatter over bootstrap samples of the targets, paired between variants.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

ROOT = Path(__file__).resolve().parent.parent
FITS = ROOT / "data/lsf_v2/fits"
ORDER = ["released", "const", "charge", "mu", "steps", "full", "q2s", "gqs", "gqms", "released+w", "gqs+n", "gqs+w", "gvr", "gvrc", "gvmr", "ugvr"]  # the first ones: models of 2026-12-26, see lsf_v2.py
rng = np.random.default_rng(3)


def final():
    """Fits of the adopted LSF (gvrc) with the window cuts of the catalogue, as links in one tree: the clean ones, and for stars without affected windows the older ones,
    which are the same (chi2 to 1e-8, 14 stars). gvr differs from gvrc for red stars only."""
    out = FITS.with_name("fits_final")
    colour = {n: c for f in ("nulls_v2", "red_v2") for n, c in Table.read(ROOT / f"selections/{f}.ecsv").to_pandas().astype({"source_id": str}).set_index("source_id").bp_rp.items()}
    counts = pd.concat([pd.read_parquet(ROOT / f"data/{x}/gates.parquet") for x in ("xmatch", "xmatch_control")])
    affected = set(counts.source_id[counts.n_bad > 0].astype(str))
    for name in ("orb6", "orb6_boot", "resolved", "nulls_a", "nulls_b", "inject_a", "inject_b", "red"):
        clean, old = FITS.with_name("fits_clean") / name / "gvrc", [FITS / name / v for v in ("gvrc", "gvr")]
        found = {f.name for d in (clean, *old) for f in (d / "lin").glob("*_joint.ecsv")}
        missing = []
        for f in sorted(found):
            star = f.removesuffix("_joint.ecsv").split("_")[-1]
            ok = [clean] + ([] if name in ("orb6", "orb6_boot", "resolved") or star in affected else old if colour[star] < 1.7 else old[:1])
            d = next((d for d in ok if (d / "lin" / f).exists() and (d / "quad" / f).exists()), None)
            if d is None:
                missing.append(star)
                continue
            for m in ("lin", "quad"):
                link = out / name / "gvrc" / m / f
                link.parent.mkdir(parents=True, exist_ok=True)
                link.unlink(missing_ok=True)
                link.symlink_to(d / m / f)
        if (FITS / name / "truth.ecsv").exists():
            t = out / name / "truth.ecsv"
            t.unlink(missing_ok=True)
            t.symlink_to(FITS / name / "truth.ecsv")
        print(f"{name}: {len(found) - len(missing)} of {len(found)} fits" + (f", missing {missing[:5]}" if missing else ""))
    return out


def number(x):
    try:
        return float(x)
    except ValueError:
        return x


def read(path):
    """One-row fit result; much faster than Table.read for thousands of files (as ingest.read_fit, but with the names)."""
    lines = [x for x in path.read_text().splitlines() if x and not x.startswith("#")]
    head, row = lines[0].split(), next(csv.reader([lines[1]], delimiter=" ", quotechar='"'))
    return {k: v if k in ("target", "orb6") else number(v) for k, v in zip(head, row, strict=True)}


def load(name):
    o, level = [], {}
    for v in ORDER:
        rows = []
        for f in sorted((FITS / name / v / "lin").glob("*_joint.ecsv")):
            q = FITS / name / v / "quad" / f.name
            if q.exists():
                rows.append((f, *(read(x) for x in (f, q))))
        if rows:
            # another noise model rescales chi2: scale the limit for the quadratic model with it
            level[v] = np.median([a["chi2"] / a["dof"] for _, a, _ in rows])
            limit = 0.5 * (level[v] / level["released"] if "+" in v else 1)
            for f, a, b in rows:
                r = b if (a["chi2"] - b["chi2"]) / a["n_win"] > limit else a
                o.append(r | dict(v=v, name=f.name.removesuffix("_joint.ecsv"), target=str(r["target"]), model="quad" if r is b else "lin"))
    t = pd.DataFrame(o)
    k = t.v.value_counts()
    t = t[t.v.isin(k[k > 0.5 * k.max()].index)]  # not the variants run for a few targets only
    n = t.groupby("name").v.nunique()
    t = t[t.name.isin(n[n == t.v.nunique()].index)]  # targets fitted with every variant
    return t.assign(gain=(t.chi2_single - t.chi2) / t.n_win, chi1=t.chi2_single / t.dof, chi=t.chi2 / t.dof)


def table(t, stats):
    """Statistics per variant, and the paired bootstrap error of the difference from the released LSF."""
    p, names = {v: g.set_index("name") for v, g in t.groupby("v")}, sorted(t.name.unique())
    boots = [rng.choice(names, len(names)) for _ in range(300)]
    rows = {}
    for v in [v for v in ORDER if v in p]:
        r = {}
        for k, f in stats.items():
            x = f(p[v].loc[names])
            d = np.array([f(p[v].loc[b]) - f(p["released"].loc[b]) for b in boots]) if v != "released" else np.zeros(1)
            r[k] = f"{x:.3g}" + (f" ({d.std():.1g})" if v != "released" else "")
        rows[v] = r
    print(pd.DataFrame(rows).T.to_string())


def false_pairs(t, g):
    t, stats = t.assign(g=t.name.map(g)), FALSE
    for a, b in ((0, 20), (0, 10.5), (10.5, 11), (11, 11.6), (11.6, 12.2), (12.2, 13)):
        s = t[t.g.between(a, b)]
        if s.name.nunique() >= 8:
            print(f"\n G {a}-{b}: {s.name.nunique()} stars")
            table(s, stats)


FALSE = {"chi2 single": lambda x: x.chi1.median(), "gain med": lambda x: x.gain.median(), "gain 90%": lambda x: x.gain.quantile(0.9), "f med": lambda x: x.f.median(),
             "f>.2": lambda x: (x.f > 0.2).mean(), "f>.2 & rho>20": lambda x: ((x.f > 0.2) & (x.rho > 20)).mean(), "f>.05 & rho>30": lambda x: ((x.f > 0.05) & (x.rho > 30)).mean(),
             "eff. sep 90%": lambda x: (x.rho * np.sqrt(x.f) / (1 + x.f)).where(x.rho < 100).quantile(0.9)}


def singles():
    s = pd.read_csv(ROOT / "data/dpac_check/stars.csv")
    false_pairs(load("singles"), dict(zip(s.source_id.astype(str), s.g)))


def nulls():
    g = {}
    for f in ("inject_nss_hosts", "inject_q_bright_hosts"):
        g |= {str(a): float(b) for a, b in Table.read(ROOT / f"selections/{f}.ecsv").iterrows("source_id", "g")}
    false_pairs(load("nulls"), g)


def offsets(t, x, y):
    fit, tru = t[["dra*", "ddec"]].values.astype(float), np.c_[x, y].astype(float)
    a, b = np.hypot(*(fit - tru).T), np.hypot(*(fit + tru).T)
    s = np.where(a <= b, 1, -1)
    rho = np.hypot(*tru.T)
    dpa = (np.degrees(np.arctan2(*(fit * s[:, None]).T) - np.arctan2(*tru.T)) + 180) % 360 - 180
    return t.assign(dpos=np.minimum(a, b), mirror=s < 0, rho_t=rho, drho=t.rho - rho, dpa=dpa)


COMMON = {"chi2": lambda x: x.chi.median(), "chi2 single": lambda x: x.chi1.median(), "|dpos| med": lambda x: x.dpos.median(), "|dpos| 80%": lambda x: x.dpos.quantile(0.8),
          "drho med": lambda x: x.drho.median(), "|drho| med": lambda x: x.drho.abs().median(), "wrong side": lambda x: x.mirror.mean()}


def orb6():
    t = load("orb6")
    t = offsets(t, t.orb_dra, t.orb_ddec)
    b = set(Table.read(ROOT / "data/calib_targets.ecsv")["source_id"].astype(str))
    for n, s in (("bright", t[t.name.isin(b)]), ("faint", t[~t.name.isin(b)])):
        print(f"\n {n}: {s.name.nunique()} pairs")
        table(s, COMMON | {"f med": lambda x: x.f.median()})


def resolved():
    t, r = load("resolved"), Table.read(ROOT / "selections/resolved_calib.ecsv").filled(0).to_pandas().set_index("target")
    r.index = r.index.astype(str)
    m = r.loc[t.name]
    sg, tau = np.where(m.index == m.source_id.astype(str), 1, -1), t.tref.values - 2017.5
    x = sg * (m.ra_diff * np.cos(np.radians(m.dec_primary)) * 3.6e6 + m.pmra_diff * tau + 0.5 * m.acceleration_ra_diff * tau**2)
    y = sg * (m.dec_diff * 3.6e6 + m.pmdec_diff * tau + 0.5 * m.acceleration_dec_diff * tau**2)
    t = offsets(t, x.values, y.values).assign(ddg=-2.5 * np.log10(t.f.values) - m.dg.values, dg=m.dg.values, g=m.g.values)
    good = t.groupby("name").mirror.transform("max") == 0
    st = COMMON | {"ddG med": lambda x: x.ddg.median(), "|ddG| med": lambda x: x.ddg.abs().median()}
    for n, s in (("all", t), ("right side in all, dG<2", t[good & (t.dg < 2)]), ("right side in all, dG>2", t[good & (t.dg >= 2)])):
        print(f"\n {n}: {s.name.nunique()} pairs")
        table(s, st)


def inject(name="inject"):
    t, r = load(name), Table.read(FITS / name / "truth.ecsv").to_pandas().set_index("name")
    m = r.loc[t.name]
    t = offsets(t, m.dra.values, m.ddec.values).assign(ft=m.f.values, inj=m.rho.values)
    t["ok"] = (t.dpos < 0.3 * t.inj) & (np.abs(np.log(t.f / t.ft)) < 0.5)
    st = {"recovered": lambda x: x.ok.mean(), "gain med": lambda x: x.gain.median(), "|dpos| med": lambda x: x.dpos.median(), "drho med": lambda x: x.drho.median(),
          "|drho| med": lambda x: x.drho.abs().median(), "f/f_true": lambda x: (x.f / x.ft).median(), "|ln f/f_true|": lambda x: np.log(x.f / x.ft).abs().median(), "wrong side": lambda x: x.mirror.mean()}
    print("recovered = position within 30 % of rho (mirror allowed) and f within a factor 1.65")
    for n, s in [("all", t)] + [(f"rho={r}", t[t.inj == r]) for r in sorted(t.inj.unique())] + [(f"f={f}", t[t.ft == f]) for f in sorted(t.ft.unique())]:
        print(f"\n {n}: {s.name.nunique()} injections")
        table(s, st)


def sample():
    return Table.read(ROOT / "selections/nulls_v2.ecsv").to_pandas().assign(name=lambda x: x.source_id.astype(str)).set_index("name")


def nulls_a(name="nulls_a"):
    t, m = load(name), sample()
    k = m.loc[t.name]
    groups = [("low RUWE", (k.kind == "lowruwe") & (k.bp_rp < 1.7)), ("low RUWE, high A_h", (k.kind == "lowruwe") & (k.hamp_rel >= 1) & (k.bp_rp < 1.7)),
              ("NSS", (k.kind == "nss") & (k.bp_rp < 1.7)), ("red, BP-RP 1.7-2.5", k.bp_rp.between(1.7, 2.5)), ("red, BP-RP > 2.5", k.bp_rp > 2.5)]
    for n, sel in groups:
        s = t[sel.values]
        print(f"\n#### {n}")
        table(s, FALSE)
        if n in ("low RUWE", "NSS"):
            for a, b in ((6, 10), (10, 11), (11, 11.6), (11.6, 12.4), (12.4, 13)):
                q = s[s.name.map(m.g).between(a, b)]
                print(f" G {a}-{b}: {q.name.nunique()}")
                table(q, {x: FALSE[x] for x in ("chi2 single", "gain med", "gain 90%", "f>.2 & rho>20", "f>.05 & rho>30")})


def margin_a(half="a", colour=1.7):
    """As margin, for the larger sample: thresholds from all nulls of the same G and fitted f, injections by f, rho, G and colour."""
    m = sample()
    n, i, r = load(f"nulls_{half}"), load(f"inject_{half}"), Table.read(FITS / f"inject_{half}/truth.ecsv").to_pandas().set_index("name")
    r = r.loc[i.name]
    i = offsets(i, r.dra.values, r.ddec.values).assign(ft=r.f.values, inj=r.rho.values, host=r.host.astype(str).values)
    n = n.assign(host=n["name"])
    i["ok"] = (i.dpos < 0.3 * i.inj) & (np.abs(np.log(i.f / i.ft)) < 0.5)
    vs = [v for v in ORDER if v in set(i.v) & set(n.v)]
    for t in (n, i):
        t["g"], t["c"] = t.host.map(m.g), t.host.map(m.bp_rp)
        t["gb"], t["faint"] = np.digitize(t.g, [10, 11, 11.6, 12.4]), t.f < 0.1
    for label, red in (("normal colours", False), ("red", True)):
        a, b = n[(n.c >= colour) == red], i[(i.c >= colour) == red]
        if red:
            a, b = a.assign(gb=0), b.assign(gb=0)
        cells = {"all": lambda x: x.ft > 0} | {f"f={f}": lambda x, f=f: x.ft == f for f in sorted(b.ft.unique())} | {f"rho={q:.0f}": lambda x, q=q: x.inj == q for q in sorted(b.inj.unique())}
        cells |= {f"G {l}-{h}": lambda x, l=l, h=h: x.g.between(l, h) for l, h in ((6, 11), (11, 11.6), (11.6, 13))}
        for far in (0.03, 0.1):
            def rates(hs):
                w, o = pd.Series(hs).value_counts(), {}
                for v in vs:
                    p, q = (x[x.v == v] for x in (a, b))
                    p, q = (x.loc[x.index.repeat(x.host.map(w).fillna(0).astype(int))] for x in (p, q))
                    thr = {(k, z): np.quantile(np.where(c.faint == z, c.gain, 0), 1 - far / 2) for k, c in p.groupby("gb") for z in (False, True)}
                    det = q.ok & (q.gain > [thr.get(k, np.inf) for k in zip(q.gb, q.faint)])
                    o[v] = [det[c(q)].mean() for c in cells.values()]
                return pd.DataFrame(o, index=list(cells)).T
            hosts = sorted(set(a.host) & set(b.host))
            x, boots = rates(hosts), [rates(rng.choice(hosts, len(hosts))) for _ in range(60)]
            e = {v: np.nanstd([(z.loc[v] - z.loc["released"]).values for z in boots], axis=0) for v in vs}
            print(f"\n {label}: {len(hosts)} injections, detected and right at {far:.0%} false alarms (error of the difference from released)")
            print(pd.DataFrame({v: [f"{p:.2f} ({q:.2f})" for p, q in zip(x.loc[v], e[v])] for v in vs}, index=x.columns).to_string())


def margin(name="inject"):
    """Detections at a fixed false-alarm rate: threshold on the gain from the nulls of the same G and fitted f, separately for each LSF."""
    n, i, r = load("nulls"), load(name), Table.read(FITS / name / "truth.ecsv").to_pandas().set_index("name")
    g = {}
    for f in ("inject_nss_hosts", "inject_q_bright_hosts"):
        g |= {str(a): float(b) for a, b in Table.read(ROOT / f"selections/{f}.ecsv").iterrows("source_id", "g")}
    m = r.loc[i.name]
    i = offsets(i, m.dra.values, m.ddec.values).assign(ft=m.f.values, inj=m.rho.values, host=m.host.astype(str).values)
    i["ok"] = (i.dpos < 0.3 * i.inj) & (np.abs(np.log(i.f / i.ft)) < 0.5)
    n = n[n.v.isin(set(i.v))].assign(host=lambda x: x["name"])
    for t in (n, i):
        t["gb"], t["faint"] = np.digitize(t.host.map(g), [11, 12]), t.f < 0.1
    hosts = sorted(n.host.unique())
    cells = [("all", i.ft > 0)] + [(f"f={f}", i.ft == f) for f in sorted(i.ft.unique())] + [(f"rho={q}", i.inj == q) for q in sorted(i.inj.unique())]
    cells += [(f"G {a}-{b}", i.host.map(g).between(a, b)) for a, b in ((9, 11), (11, 11.6), (11.6, 13))]

    def rates(hs, far):
        w, o = pd.Series(hs).value_counts(), {}
        for v in [v for v in ORDER if v in set(i.v)]:
            a, b = n[n.v == v], i[i.v == v]
            a, b = a.loc[a.index.repeat(a.host.map(w).fillna(0).astype(int))], b.loc[b.index.repeat(b.host.map(w).fillna(0).astype(int))]
            # false alarms are counted over all nulls of the G bin: a null fitted with the other kind of f is no alarm here
            thr = {(k, z): np.quantile(np.where(c.faint == z, c.gain, 0), 1 - far / 2) for k, c in a.groupby("gb") for z in (False, True)}
            det = b.ok & (b.gain > [thr.get(k, np.inf) for k in zip(b.gb, b.faint)])
            o[v] = [det[c.reindex(b.index)].mean() for _, c in cells]
        return pd.DataFrame(o, index=[c for c, _ in cells]).T

    for far in (0.05, 0.1):
        x, boots = rates(hosts, far), [rates(rng.choice(hosts, len(hosts)), far) for _ in range(60)]
        e = {v: np.nanstd([(b.loc[v] - b.loc["released"]).values for b in boots], axis=0) for v in x.index}
        print(f"\n fraction detected and right, false-alarm rate {far:.0%} (error of the difference from released)")
        print(pd.DataFrame({v: [f"{a:.2f} ({b:.2f})" for a, b in zip(x.loc[v], e[v])] for v in x.index}, index=x.columns).T.to_string())


if __name__ == "__main__":
    if "--clean" in sys.argv:
        sys.argv.remove("--clean")
        FITS = FITS.with_name("fits_clean")
    for k in sys.argv[1:] or ["singles", "nulls", "orb6", "resolved", "inject", "margin"]:
        print(f"\n===== {k}")
        f, _, arg = k.partition(":")  # margin:inject_rel
        globals()[f](*[arg] * bool(arg))
