"""Numbers of the paper that come from the full run: fills in the \\todo{...} of paper/gaia_pairs.tex.

    uv run scripts/paper_numbers.py [DIR] [--orbits DIR]     # after finalize.py and q_validate.py: table of old and new values, DIR = paths.CATALOGUE
    uv run scripts/paper_numbers.py [DIR] --apply            # write them into the paper. The \\todo stay around those that need a look (marked LOOK or by hand)
    uv run scripts/paper_numbers.py data/catalogue --orbits data/epoch_image/nss_orbit_test --check     # on the v1 catalogue: must give the values printed in the paper
                                                                                                      (but for two that v1 rounded wrongly: 81.2 % to 82, 6.4 % to 7)

The \\todo hold the v1 values (arXiv:2612.32202v1), which is also the test. LOOK: changed enough that the sentence around it may no longer be true. Numbers outside a
\\todo that depend on the run are listed at the end. DIR_nowide (a copy of the catalogue without the wide refits) gives what these add.
"""
import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

import paths
import qvalue as Q

TEX = Path("paper/gaia_pairs.tex")
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def count(x):
    x = int(round(x))
    return f"{x:,}".replace(",", "\\,") if x >= 10000 else str(x)


def f(x, d=0):
    return f"{x + 1e-9:.{d}f}"


def rng(a, b, d=0):
    return f"{f(a, d)}--{f(b, d)}"


def threshold(qmap, g, rho, fl):
    """smallest gain per window that passes the q cut there"""
    d = np.geomspace(0.05, 500, 4000)
    return float(d[Q.qvalues(qmap, np.full(4000, g), np.full(4000, rho), np.full(4000, fl), d) < 0.03].min())


def against_v1(c, old=Path("data/catalogue/fullrun.parquet")):
    """v2 against the published catalogue: common and new detections (Appendix app:v1)"""
    if not old.exists():
        return [None] * 7
    o = pd.read_parquet(old, columns=["source_id", "rho", "q", "detected", "flag"]).set_index("source_id")
    n = c.drop_duplicates("source_id").set_index("source_id")
    o = o.loc[n.index]
    was, now = o.detected.fillna(False).astype(bool), n.detected.fillna(False).astype(bool)
    drho = (n.rho.astype(float) - o.rho.astype(float)).abs()
    new = now & ~was
    if not new.any():
        return [None] * 7
    excluded = new & (o.flag.fillna("") != "")
    missed = new & ~excluded & (o.q >= 0.03)
    faint = new & (n.f < 0.05) & (n.rho >= 40)
    return [f(100 * (was & now).sum() / was.sum(), 1), f(drho[was & now].median(), 1), count(new.sum()), count(excluded.sum()), f(100 * (o.q[missed] < 0.1).mean()),
            f(100 * (drho[missed] < np.maximum(5, 0.15 * n.rho[missed].astype(float))).mean()), f(100 * faint.sum() / new.sum())]


def values(cat_dir, orbits, nowide):
    """(value in v1, new value or None) in the order of the paper"""
    num, qv = (json.loads((cat_dir / x).read_text()) for x in ("results_numbers.json", "q_validate.json"))
    c, k = (pd.read_parquet(cat_dir / f"{x}.parquet") for x in ("fullrun", "control"))
    s, main, floor = num["soar"], qv["main_range"], qv["near_floor"]
    P, F, det = num["n_pair"], num["n_near_floor"], num["n_detected"]
    bound, below = 100 * main["envelope"] / main["detections"], 100 * floor["envelope"] / floor["detections"]
    nulls, passing = sum(b["nulls"] for b in main["bins"]), sum(b["main"] for b in main["bins"])
    pair = c[c["cls"] == "pair"]
    kp = k[k["cls"] == "pair"]
    kp = kp.assign(mpf=kp["mp"].astype(float) > 2, ahf=kp["hamp"].astype(float) <= kp["hamp_p90"].astype(float), nor=kp["hamp_p90"].isna(), ruf=~(kp["ruwe"].astype(float) > 1.4))
    kp["ok"] = ~(kp.mpf | kp.ahf | kp.nor | kp.ruf)  # without a reference for A_h (few) a star is no target, but does not count as failing the cut
    near, far = kp[kp.rho <= 200], kp[kp.rho > 200]
    pct = lambda x, d=0: f(100 * float(np.mean(x)), d)  # noqa: E731
    row = lambda x: [count(len(x)), pct(x.ok), pct(x.mpf), pct(x.ahf), pct(x.ruf)]  # noqa: E731
    mid = kp[kp.rho.between(60, 200)]
    close = s["floor_test"]["soar_below40"]
    nclose = close["near_floor"]["n"] + close["pair"]["n"]
    null = Q.null_mask(c)
    quad = pair[pair["model"] == "quad"]
    acc = [num["nss_acc"][f"sig>20_f{x}"]["within30"] * 100 for x in ("0-0.1", "0.1-0.3", "0.3-0.6")]
    qmap = Q.load(cat_dir / "qmap.npz")
    weak = pair[pair["warn"].fillna("").str.contains("weak")]
    gain = None
    if (nowide / "fullrun.parquet").exists():
        gain = f(100 * (1 - (pd.read_parquet(nowide / "fullrun.parquet", columns=["cls"]).cls == "pair").sum() / P))
    ids = [int(x) for x in Path("paper/figs/gallery_breakdown.txt").read_text().split()][1:3]
    gal = c.set_index("source_id").loc[ids]
    a, b = (gal.iloc[i] for i in (0, 1))
    same = abs(a.rho - b.rho) < 3 and abs(a.f - b.f) < 0.05
    o = Table.read(orbits / "summary.ecsv").to_pandas()
    od, og = o[o.det], o[o.good]
    strict = og[og.loss_free <= 0.5]
    # beta_eff has PART of the centroid shift beyond the centre of light; v1 had all of it
    beta = Table.read(orbits / "beta_eff.ecsv")
    part = beta.meta.get("part", 1)
    q_of = lambda b: (b - og.k) / (1 - b + og.k)  # noqa: E731
    dq = (q_of(og.beta + part * (og.beta_raw - og.beta)) - og.q).abs().max()  # without the five astrometric terms
    full = og.q.median() - q_of(og.beta + (og.beta_eff - og.beta) / part).median()
    both = (od.ti_corr.abs() > 0.9) & (od.dP.abs() < 0.1)
    cuts = [x for i in range(5) for lib in ("bright", "faint") for x in (count(qv["cuts"][lib][i]["det"]), f(100 * qv["cuts"][lib][i]["fdr"], 1))]
    acc_all, soar, median = num["acc"], count(s["main"]["n"]), f(s["main"]["median_mas"], 1)
    up = f(np.ceil(bound))
    v = [
        ("183\\,277", count(P)), ("9693", count(F)), ("1", up), ("4", f(below)), ("3.8", median), ("472", soar),  # abstract
        ("1", f(100 * (c["model"][null] == "quad").mean(), 0 if (c["model"][null] == "quad").mean() > 0.005 else 1)), ("0.3", f(num["red_chi2_median"], 1)),
        ("41", f(b.rho)), ("0.88", f((a.f + b.f) / 2, 2) if same else None), ("1.85", f(b.dchi2_win, 2)), ("3.54", f(threshold(qmap, b.g, b.rho, b.f), 2)),
        ("0.5", f(100 * num["n_near_neighbour_det"] / det, 1)), ("0.7", f(100 * num["n_poor_fit_det"] / det, 1)),
        ("472", soar), ("3.8", median), ("20", count(nclose)), ("10--20", None), ("33\\,042", count(nulls)), ("1", up), ("4", f(below)), ("73", pct(near.ok)), ("12", pct(far.ok)),  # validation table
        ("2", gain), ("472", soar), ("3.8", median), ("0.19", f(100 * num["no_error"]["all"]["frac"], 2)), ("five", None),
        ("1", up), ("4", f(below)), ("33\\,042", count(nulls)), ("138", count(passing)), ("2.0", f(100 * main["all_null"] / main["detections"], 1)), ("0.73", f(bound, 2)),
        ("11\\,700", count(round(len(weak), -2)) if len(weak) else None), ("4.3", f(below, 1)), ("six", WORDS[min(12, round(below / bound))]),
        ("20", count(nclose)), ("8", f(close["near_floor"]["median_mas"])), ("13", f(close["pair"]["median_mas"])), ("17", f(s["floor_test"]["soar_40_60"]["near_floor"]["median_mas"])), ("10--20", None),
        *zip(("2458", "73", "24", "4", "3"), row(near)), *zip(("1054", "62", "35", "6", "3"), row(near[near.f >= 0.3])),
        *zip(("1404", "82", "15", "3", "2"), row(near[near.f < 0.3])), *zip(("428", "12", "88", "28", "8"), row(far)),
        ("2886", count(len(kp))), ("0.02", f(pair.f[pair.rho >= 200].median(), 2)), ("2.46", f(len(near) / 1000, 2)), ("1.8", f((pair.rho < 200).sum() / 1e5, 1)),
        ("55", f(100 * det / ((c["status"] == "ok") & ~Q.not_judged(c)).sum())), ("183\\,277", count(P)), ("9693", count(F)),
        ("1447", count(num["wds"]["det_wds_lt0p3as"])), ("35", f(100 * (num["pa_ecl"]["0-20"]["max_over_min"] - 1))),
        ("7", f(100 * num["det_frac"]["hamp_rel"]["1-1.2"]["frac"])), ("90", f(100 * num["det_frac"]["hamp_rel"]["10-30"]["frac"])),
        ("0.48", f(num["ms_offset"]["targets"][0][1] - num["ms_offset"]["targets"][-1][1], 2)), ("3", f(100 * num["unbound"]["f0-0.1"]["lo2sig"])),
        ("85", f(100 * acc_all["sig>5"]["within30"])), ("1.24", f(acc_all["sig>0"]["mdyn_min_median"], 2)), ("5", pct(quad["quad_mdyn_min"].dropna() > 100)),
        ("54", f(num["sep_au"]["targets"]["median"])), ("12--241", rng(*num["sep_au"]["targets"]["p5_p95"])), ("49", pct(mid.ok[mid.f > 0.6])), ("77", pct(mid.ok[mid.f <= 0.6])),
        ("2757", count(num["nss_acc"]["targets_detected"])), ("89--97", rng(min(acc), max(acc))),
        ("5", f(100 * num["triples"]["pairs_with_resolved"] / P)), ("29", f(num["triples"]["ratio_median"])),
        ("279", count(len(od))), ("80", count((od.rho < 40).sum())), ("72", pct(od.gain_fix > 0)), ("56", pct(both)), ("279", count(len(od))), ("138", count(len(og))),
        ("1.23", f(og.M_dyn.median(), 2)), ("0.78--2.31", rng(og.M_dyn.quantile(0.1), og.M_dyn.quantile(0.9), 2)), ("7", f(100 * (1 - strict.M_dyn.median() / og.M_dyn.median()))),
        ("0.09", f(full, 2) if part < 1 else None), ("0.07", f(np.ceil(100 * dq) / 100, 2)), ("0.72", f(og.q.median(), 2)), ("1.20", f(np.nanmedian(og.M_dyn / og.M_ms), 2)),
        ("183\\,277", count(P)), ("9693", count(F)), ("1", up), ("4", f(below)), ("472", soar), ("3.8", median), ("10--20", None), ("73", pct(near.ok)), ("12", pct(far.ok)),  # conclusions
        ("insert date", None), ("0.5", None), ("five", None), *zip(("99.6", "1.1", "23\\,737", "1632", "72", "72", "54"), old := against_v1(c)), ("13\\,626", count(F) if old[0] else None), ("4.2", f(below, 1) if old[0] else None), ("472", soar),
        *zip(("24\\,403", "0.8", "140\\,090", "0.3", "28\\,591", "1.4", "154\\,952", "0.6", "30\\,474", "1.7", "165\\,412", "0.9", "31\\,516", "2.1", "172\\,596", "1.1", "32\\,349", "2.2", "177\\,795", "1.3"), cuts),
        ("0.73", f(bound, 2)), ("0.69--0.87", rng(*(100 * main["envelope_p16_50_84"][i] / main["detections"] for i in (0, 2)), 2)),
    ]
    unusable = int((c["status"] != "ok").sum() + Q.not_judged(c)[(c["status"] == "ok").to_numpy()].sum())
    outside = {"5970 targets with unusable windows (Sect. catalogue)": unusable, "87 targets with G < 5.6 (Sect. nulls)": int((c["g"] < 5.6).sum()),
               "0.2 % excluded for their windows (Sect. epochimages)": f(100 * Q.bad_windows(c)[(c["status"] == "ok").to_numpy()].sum() / len(c), 2),
               "f ~ 0.015 of most of the added pairs: median f of the weak pairs": round(float(weak.f.median()), 3) if len(weak) else None,
               "more than half of the pairs beyond 200 mas have f < 0.02": pct(pair.f[pair.rho >= 200] < 0.02) + " %",
               "SOAR: separations of the 28 close pairs, half below 40 mas": f"{close['near_floor']['n']} below, {close['pair']['n']} above; within 20 mas {s['main']['within20']} of {s['main']['n']}",
               "motion about as often unphysical as at f > 0.6": f"{100 * num['unbound']['f0-0.1']['lo2sig']:.1f} and {100 * num['unbound']['f0.6-1.01']['lo2sig']:.1f} %"}
    return v, outside


def number(x):
    x = [float(y) for y in re.findall(r"\d+(?:\.\d+)?", x.replace("\\,", ""))]
    return x[0] if x else None


def look(old, new):
    a, b = number(old), number(new)
    if a is None or b is None:
        return old != new
    return abs(b - a) > max(0.15 * abs(a), 1.01 * 10.0 ** -(len(old.split("--")[0].split(".")[1]) if "." in old else 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", type=Path, default=Path(paths.CATALOGUE)); ap.add_argument("--orbits", type=Path, default=Path(paths.NSS_ORBITS))
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    tex = TEX.read_text()
    found = [m for m in re.finditer(r"\\todo\{([^{}]*)\}", tex) if not tex[tex.rfind("\n", 0, m.start()) + 1:m.start()].lstrip().startswith("%")]
    v, outside = values(a.dir, a.orbits, Path(f"{a.dir}_nowide"))
    # numbers may have come or gone since: align the two sequences
    match = {}
    for t, i0, i1, j0, _ in difflib.SequenceMatcher(None, [m[1] for m in found], [x[0] for x in v], autojunk=False).get_opcodes():
        if t == "equal":
            match |= {i: j0 + i - i0 for i in range(i0, i1)}
    out, last, wrong, n = [], 0, 0, dict(filled=0, look=0, hand=0)
    for i, m in enumerate(found):
        line = tex.count("\n", 0, m.start()) + 1
        new = v[match[i]][1] if i in match else None
        ctx = re.sub(r"\s+", " ", tex[max(0, m.start() - 45):m.end() + 25])
        kind = "hand" if new is None else "look" if look(m[1], new) else "filled"
        n[kind] += 1
        wrong += new is not None and new != m[1]
        if not a.check or (new is not None and new != m[1]):
            print(f"{line:5d} {'by hand' if kind == 'hand' else 'LOOK   ' if kind == 'look' else '       '} {m[1]:>12s} -> {new or '?':12s} ...{ctx}" + ("" if i in match else "   (not known to this script)"))
        out += [tex[last:m.start()], m[0] if new is None else new if kind == "filled" else f"\\todo{{{new}}}"]
        last = m.end()
    if a.check:
        print(f"{len(found) - n['hand'] - wrong} of {len(found) - n['hand']} computed values are those of the paper; {n['hand']} by hand")
        sys.exit(wrong > 2)
    print("\nNot in a \\todo:")
    for x, y in outside.items():
        print(f"   {x}: {y}")
    print(f"\n{n['filled']} filled in, {n['look']} to look at, {n['hand']} by hand")
    if a.apply:
        TEX.write_text("".join(out) + tex[last:])
        print(f"written to {TEX}")


if __name__ == "__main__":
    main()
