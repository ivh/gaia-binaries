"""Build the catalogue from full-run fit results: one row per target, blind model choice, detection class,
recipe errors, flags. Output parquet (+ optional SQLite / ECSV) for downloads and the website.

    uv run scripts/ingest.py LIST.ecsv ROOT OUT.parquet [--sqlite OUT.sqlite] [--ecsv OUT.ecsv] [--xmatch DIR]

LIST: target list of the run (source_id, g, ecl_lat, ruwe, mp, hamp, hamp_p90, tile). ROOT: full-run directory
(fetched/<tile>.done, fits/{lin,quad}/<sid>_joint.ecsv or <sid>.failed). Optional caches joined in when present:
data/colours.ecsv (BP-RP used by the fit), data/astrometry.parquet (scripts/fill_astrometry.py),
data/xmatch/lpv.parquet (scripts/fetch_lpv.py), data/xmatch/nss_orbit.parquet (scripts/xmatch_nss.py).

Rules (paper Sects. tref, disc_nulls, errors):
- model: quadratic if it lowers chi2 by more than 0.5 per window, else linear;
- detected: q < Q_DET, rho <= PAIR_MAX (250 mas) and not suspect. q: false-discovery q-value near the fitted (G, rho, f) and dchi2/window, from the
  in-sample NSS nulls (scripts/qvalue.py, map in data/catalogue/qmap.npz). Without the map: dchi2/window > thr_det (per G
  bin and f >= / < 0.1 from selections/det_threshold.ecsv, or > 3 / > 5 without it); thr_det is kept as a column;
- suspect (flag column, overrides the class): 'bad_windows' (more than 5 % of the windows saturated or with mixed gates, column
  bad_frac from XMATCH/gates.parquet = scripts/saturation.py count) and single-star chi2 missing (detection cannot be judged); for detections,
  rho > 600 mas or |mu_rel| > 100 mas/yr (runaway fits); 'red' (very red stars, with v1 also 'lpv' = DR4 long-period variables) in the
  region of RED_RULES, where such stars give false close pairs many times more often than other targets;
- errors: formal x 4.1 (median bootstrap/formal ratio of the calibration) and, for positions, a floor of
  1.3 mas per axis in quadrature; NaN where the formal error is (Hessian not positive definite). The full run has no bootstraps, so these are recipe errors, not measured ones.

With --wide, the wide-seed refits (joint_fit --wide) replace the default fits for the sources of the rule list
(column wide: which models came from them). Unprefixed parameters are those of the chosen model; lin_* and quad_* hold both fits (with recipe errors), so that
users can apply their own model choice. Kepler checks of the quadratic fit (a projected relative acceleration
points from the companion to the primary and is at most G M / rho^2): quad_acc_angle (deg between a and -r),
quad_acc_tan_sig (tangential component / its error), quad_mdyn_min (M_sun needed for |a| at r = rho, from the
parallax). lq_dpos: distance between the lin and quad positions at tref.
outside_range: otherwise accepted fits above 250 mas, retained but not counted as detections.
warn (does not change the class): 'dr4_secondary' (secondary in any DR4 resolved pair), 'near_neighbour' (DR4 resolved companion within 1.6"), 'poor_fit' (fit passing the cuts with reduced chi2 > 1,
against a median of 0.3: light from a neighbour, saturation or a wrong model), 'red' / 'lpv' (all such targets), 'faint_close' (detected,
f < 0.1, rho < 60 mas: position unreliable) and 'faint_wide' (f < 0.06, rho > 150 mas: rho probably too small; only for fits without wide seeds,
which place such companions correctly, data/epoch_image/inject_faint_wide). nss_type / nss_rmax: most
significant nss_two_body_orbit solution and its predicted maximum relative separation a(1+e) [mas] for 1.5 M_sun.
"""
import argparse
import csv
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

import qvalue

THR_QUAD, THR_DET, THR_DET_FAINT, F_FAINT = 0.5, 3.0, 5.0, 0.1  # fixed rule, used without THR_TABLE
THR_TABLE = Path("selections/det_threshold.ecsv")  # per G and f regime, scripts/det_threshold.py
Q_MAP = Path("data/catalogue/qmap.npz")  # scripts/qvalue.py
Q_DET = 0.03  # global FDR of the detections ~0.9 % (2-fold null cross-validation), as the old threshold rule's 1.0 %
BOOT_FACTOR, FLOOR = 4.1, 1.3  # ORB6 calibration with the revised LSF (calib_v7, boot_summary.py)
RHO_MAX, MU_MAX = 600.0, 100.0  # runaway fits: beyond the seed range / window half-width, or > 0.5" of motion in DR4
PAIR_MAX = 250.0        # beyond, most fits are poor (reduced chi2 > 1 in 50 % at 250-300 mas, 5 % at 200-250) and follow neighbour light
POOR_FIT = 1.0          # reduced chi2 of the chosen model
NEAR_NEIGHBOUR = 1600.0  # mas: light of a DR4-resolved companion this close crosses the window edge at some scan angles
NEAR_FLOOR_RHO = 40.0   # below ~40 mas field-coherent LSF width changes can fake pairs (Sect. disc_scanlaw)
# Very red stars fake close pairs: suspect if BP-RP > bprp (or, with v1, a DR4 long-period variable) and rho < rho, f > f. By LSF of the fits (column lsf).
# v1 did not cover their colours. With v2 (600 stars, selections/red_v2.ecsv) the false pairs lie below 40 mas at any f, 26 % of the control stars with
# BP-RP > 3 against 2 % of normal nulls, rising from BP-RP = 2.6. At wider separations red stars, and LPVs of normal colour anywhere, behave like the others.
RED_RULES = {"v1": dict(bprp=3.0, rho=60.0, f=0.4, lpv=True), "v2": dict(bprp=2.6, rho=40.0, f=0.0, lpv=False)}
NSS_MTOT = 1.5
FAINT_CLOSE, FAINT_WIDE, FAINT_WIDE_F = 60.0, 150.0, 0.06
G_FAINT_LIB = 11.0      # full_run.LIBRARIES split
STATUS = ["ok", "failed", "unfitted", "unfetched"]
CLASSES = ["pair", "outside_range", "near_floor", "null", "suspect", "failed", "unfitted"]


def read_fit(path):
    """last two non-comment lines of a one-row ECSV; much faster than Table.read for 1e5 files.
    None if unreadable: joint_fit writes in place, so a running fit can leave a partial file."""
    try:
        lines = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
        head, row = lines[0].split(), next(csv.reader([lines[1]], delimiter=" ", quotechar='"'))
    except (OSError, IndexError, StopIteration):
        return None
    if len(row) != len(head):
        return None
    return {h: v for h, v in zip(head, row) if h not in ("target", "orb6")}


def fits_table(d, sids):
    names = {p.name for p in d.iterdir()} if d.exists() else set()
    have = [s for s in sids if f"{s}_joint.ecsv" in names]
    failed = {s for s in sids if f"{s}.failed" in names and f"{s}_joint.ecsv" not in names}
    with ThreadPoolExecutor(16) as ex:  # small-file reads are latency-bound
        rows = {s: r for s, r in zip(have, ex.map(lambda s: read_fit(d / f"{s}_joint.ecsv"), have)) if r is not None}
    df = pd.DataFrame.from_dict(rows, orient="index").apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(np.int64)
    return df, failed


def params(C):
    """Pair parameters of one set of fits with recipe errors (formal x BOOT_FACTOR, position floor)."""
    out = pd.DataFrame(index=C.index)
    for c, o in [("rho", "rho"), ("pa", "pa"), ("dra*", "dra"), ("ddec", "ddec"), ("mu_ra*", "mu_ra"),
                 ("mu_dec", "mu_dec"), ("acc_ra*", "acc_ra"), ("acc_dec", "acc_dec"), ("f", "f")]:
        out[o] = C[c] if c in C else np.nan
        out["e_" + o + "_formal"] = C["e_" + c] if "e_" + c in C else np.nan
    out["pa"] = out["pa"] % 360
    out["dG"] = -2.5 * np.log10(out["f"])
    out["mu_rel"] = np.hypot(out["mu_ra"], out["mu_dec"])
    out["acc_rel"] = np.hypot(out["acc_ra"], out["acc_dec"])
    for o in ["dra", "ddec", "rho"]:
        out["e_" + o] = np.hypot(BOOT_FACTOR * out["e_" + o + "_formal"], FLOOR)
    out["e_pa"] = np.hypot(BOOT_FACTOR * out["e_pa_formal"], np.degrees(FLOOR / out["rho"]))
    for o in ["mu_ra", "mu_dec", "acc_ra", "acc_dec", "f"]:
        out["e_" + o] = BOOT_FACTOR * out["e_" + o + "_formal"]
    return out


def det_threshold(g, f):
    thr = np.where(f < F_FAINT, THR_DET_FAINT, THR_DET)
    if THR_TABLE.exists():
        t = Table.read(THR_TABLE)
        for r in t:
            m = (g >= r["g0"]) & (g < r["g1"]) & ((f < F_FAINT) == (r["regime"] == "faint_companion"))
            thr[m] = r["thr"]
    return thr


def build(list_path, root, wide=None):
    t = Table.read(list_path)
    cat = pd.DataFrame({c: np.asarray(t[c]) for c in ["source_id", "g", "ecl_lat", "ruwe", "mp", "hamp", "hamp_p90", "tile"]})
    cat["source_id"] = cat["source_id"].astype(np.int64)
    cat["tile"] = cat["tile"].astype(str)
    cat["hamp_rel"] = cat["hamp"] / cat["hamp_p90"]
    cat["library"] = np.where(cat["g"] < G_FAINT_LIB, "bright", "faint")

    root = Path(root)
    mark = root / "fits" / "LSF"  # written by full_run.py; without it the fits are v1
    cat["lsf"] = "v2" if mark.exists() and mark.read_text().startswith("v2") else "v1"
    done = {p.name[:-5] for p in (root / "fetched").glob("*.done")}
    fetched = cat["tile"].isin(done).to_numpy()
    sids = cat["source_id"].to_numpy()[fetched]
    L, failL = fits_table(root / "fits" / "lin", sids)
    Q, failQ = fits_table(root / "fits" / "quad", sids)
    wide_lin = wide_quad = pd.Index([], dtype=np.int64)
    if wide:
        # members of the wide-refit rule (scripts/wide_list.py, frozen list from the default fits): their wide fits
        # replace the default ones; the wide seeds are a superset, so chi2 can only drop
        members = np.intersect1d(sids, np.asarray(Table.read(wide[1])["source_id"], np.int64))
        WL, _ = fits_table(root / wide[0] / "lin", members)
        WQ, _ = fits_table(root / wide[0] / "quad", members)
        wide_lin, wide_quad = WL.index.intersection(L.index), WQ.index.intersection(Q.index)
        L.loc[wide_lin, WL.columns.intersection(L.columns)] = WL.loc[wide_lin, WL.columns.intersection(L.columns)]
        Q.loc[wide_quad, WQ.columns.intersection(Q.columns)] = WQ.loc[wide_quad, WQ.columns.intersection(Q.columns)]
        print(f"wide fits adopted: lin {len(wide_lin)}, quad {len(wide_quad)} of {len(members)} rule members")
    both = L.index.intersection(Q.index)
    L, Q = L.loc[both], Q.loc[both]
    if both.empty:
        # A small reproduction sample can contain only failed fits. Keep the catalogue schema.
        empty = ["chi2", "chi2_single", "chi2_opp", "n_win", "n_tr", "dof", "tref"]
        L = L.reindex(columns=empty, fill_value=np.nan)
        Q = Q.reindex(columns=empty, fill_value=np.nan)

    gain = (L["chi2"] - Q["chi2"]) / L["n_win"]
    use_q = gain > THR_QUAD
    C = L.copy()
    for c in Q.columns:
        if c in C.columns:
            C.loc[use_q, c] = Q.loc[use_q, c]
        else:
            C[c] = np.where(use_q, Q[c], np.nan)

    out = pd.DataFrame(index=both)
    out["model"] = np.where(use_q, "quad", "lin")
    out["wide"] = np.where(both.isin(wide_quad), "lin,quad", np.where(both.isin(wide_lin), "lin", ""))
    for pre, M in (("lin_", L), ("quad_", Q)):
        par = params(M)
        par = par.drop(columns=[c for c in par.columns if c.endswith("_formal") or (pre == "lin_" and "acc" in c)])
        out = out.join(par.add_prefix(pre))
        out[pre + "dchi2_win"] = (M["chi2_single"] - M["chi2"]) / M["n_win"]
    out["lq_dpos"] = np.hypot(out["lin_dra"] - out["quad_dra"], out["lin_ddec"] - out["quad_ddec"])
    ar, ad, xr, xd = (out["quad_" + c] for c in ("acc_ra", "acc_dec", "dra", "ddec"))
    rho_q = np.hypot(xr, xd)
    out["quad_acc_angle"] = np.degrees(np.arccos(np.clip(-(ar * xr + ad * xd) / (np.hypot(ar, ad) * rho_q), -1, 1)))
    tr, td = -xd / rho_q, xr / rho_q   # unit vector perpendicular to r
    out["quad_acc_tan_sig"] = np.abs(ar * tr + ad * td) / np.hypot(out["quad_e_acc_ra"] * tr, out["quad_e_acc_dec"] * td)
    out["tref"] = C["tref"]; out["n_win"] = C["n_win"].astype(int); out["n_tr"] = C["n_tr"].astype(int)
    out["chi2_single"] = C["chi2_single"]; out["chi2_lin"] = L["chi2"]; out["chi2_quad"] = Q["chi2"]
    out["dof"] = C["dof"].astype(int)
    out["dchi2_win"] = (C["chi2_single"] - C["chi2"]) / C["n_win"]
    out["quad_gain_win"] = gain
    out["mirror_dchi2_win"] = (C["chi2_opp"] - C["chi2"]) / C["n_win"]
    par = params(C)
    out[par.columns] = par
    out = out.drop(columns=[c for c in out.columns if c.endswith("_formal") and not c.startswith(("e_dra", "e_ddec"))])

    cat = cat.merge(out, left_on="source_id", right_index=True, how="left")
    for c in ("n_win", "n_tr", "dof"):
        cat[c] = cat[c].astype("Int64")
    sid = cat["source_id"]
    cat["status"] = np.select(
        [sid.isin(both), sid.isin(failL | failQ), fetched], ["ok", "failed", "unfitted"], "unfetched")
    ok = cat["status"] == "ok"
    cat["thr_det"] = det_threshold(cat["g"].to_numpy(float), cat["f"].to_numpy(float))
    if Q_MAP.exists():
        cat["q"] = qvalue.qvalues(qvalue.load(Q_MAP), cat["g"], cat["rho"], cat["f"], cat["dchi2_win"])
        cat.loc[~ok, "q"] = np.nan
        det = ok & (cat["q"] < Q_DET)
    else:
        cat["q"] = np.nan
        det = ok & (cat["dchi2_win"] > cat["thr_det"])
    flags = {"no_single_chi2": cat["chi2_single"].isna(), f"rho>{RHO_MAX:.0f}": cat["rho"] > RHO_MAX,
             f"mu_rel>{MU_MAX:.0f}": cat["mu_rel"] > MU_MAX}
    # pair parameters of a non-detection are unconstrained (f -> 0), so runaway values matter only for detections;
    # without a single-star chi2 the detection itself cannot be judged
    gate = {"no_single_chi2": ok}
    cat["flag"] = [",".join(k for k, v in zip(flags, row) if v)
                   for row in zip(*[(gate.get(k, det) & m).to_numpy() for k, m in flags.items()])]
    suspect = cat["flag"] != ""
    cat["cls"] = np.select(
        [suspect, det & (cat["rho"] >= NEAR_FLOOR_RHO), det, ok, cat["status"] == "failed"],
        ["suspect", "pair", "near_floor", "null", "failed"], "unfitted")
    cat["detected"] = det & ~suspect
    return cat


def apply_gates(cat, xmatch):
    """Exclude stars with too many saturated or mixed-gate windows, detected or not. Can be repeated on a finished catalogue:
    the flag is taken off first and the class restored from q and rho."""
    path = Path(xmatch) / "gates.parquet"
    if not path.exists():
        print(f"no {path}: stars with bad windows are not excluded")
        return
    n = pd.read_parquet(path, columns=["source_id", "n_bad", "n_win"]).set_index("source_id")
    cat["bad_frac"] = cat["source_id"].map(n["n_bad"] / n["n_win"])
    flag = cat["flag"].fillna("")
    had = flag.str.contains("bad_windows")
    flag = flag.str.replace(",?bad_windows", "", regex=True)
    free = had & (flag == "")
    det = cat["q"] < Q_DET
    cat.loc[free, "cls"] = np.select([det & (cat["rho"] >= NEAR_FLOOR_RHO), det], ["pair", "near_floor"], "null")[free]
    cat.loc[free, "detected"] = det[free]
    bad = (cat["status"] == "ok") & qvalue.bad_windows(cat)
    cat["flag"] = flag.where(~bad, (flag + ",bad_windows").str.lstrip(","))
    cat.loc[bad, "cls"] = "suspect"
    cat.loc[bad, "detected"] = False


def add_warning(cat, mask, name):
    warn = cat["warn"].fillna("")
    add = mask.fillna(False).astype(bool) & ~warn.str.contains(name)
    cat.loc[add, "warn"] = (warn[add] + "," + name).str.lstrip(",")


def apply_range(cat, xmatch):
    """Separation limit and the warnings that go with it. Uses catalogue columns only and can be repeated on a finished
    catalogue, also after a change of PAIR_MAX (scripts/reclass.py)."""
    path = Path(xmatch) / "resolved_pair.parquet"
    redo = {"poor_fit"} | ({"dr4_secondary", "near_neighbour"} if path.exists() else set())   # set again below, always in the same order
    cat["warn"] = [",".join(w for w in x.split(",") if w not in redo) for x in cat["warn"].fillna("")]
    accepted = cat["cls"].isin(["pair", "outside_range"])
    outside = accepted & (cat["rho"] > PAIR_MAX)
    cat.loc[accepted, "cls"] = np.where(outside[accepted], "outside_range", "pair")
    cat.loc[accepted, "detected"] = ~outside[accepted]
    chi2 = cat["chi2_lin"].where(cat["model"] != "quad", cat["chi2_quad"]).astype(float)
    add_warning(cat, (accepted | (cat["cls"] == "near_floor")) & (chi2 / cat["dof"].astype(float) > POOR_FIT), "poor_fit")
    if path.exists():
        rp = pd.read_parquet(path, columns=["target", "source_id_secondary", "separation"])
        secondary = rp.loc[rp.target == rp.source_id_secondary, "target"]
        add_warning(cat, cat.source_id.isin(secondary), "dr4_secondary")
        add_warning(cat, cat.source_id.isin(rp.loc[rp.separation < NEAR_NEIGHBOUR, "target"]), "near_neighbour")


def red_rule(cat):
    return RED_RULES[cat["lsf"].iloc[0] if "lsf" in cat and len(cat) else "v1"]


def red_fakes(cat, name, member):
    """Detections of very red stars (name 'red') or long-period variables ('lpv') that are suspect under the rule of their LSF."""
    r = red_rule(cat)
    region = (cat["rho"] < r["rho"]) & (cat["f"] > r["f"])
    return (member & cat["detected"] & region & (name != "lpv" or r["lpv"])).fillna(False).to_numpy(bool)


def add_caches(cat, xmatch="data/xmatch"):
    col = Path("data/colours.ecsv")
    if col.exists():
        c = Table.read(col)
        c = pd.DataFrame({"source_id": np.asarray(c["source_id"], np.int64), "bp_rp": np.asarray(c["bp_rp"], float)})
        cat = cat.merge(c, on="source_id", how="left")
    ast = Path("data/astrometry.parquet")
    if ast.exists():
        cat = cat.merge(pd.read_parquet(ast), on="source_id", how="left")
        plx = cat["parallax"].where(cat["parallax"] > 0)
        cat["sep_au"] = cat["rho"] / plx
        # a [mas/yr^2] <= 4 pi^2 M plx^3 / rho^2 (au, yr, M_sun; projected r <= true r)
        cat["quad_mdyn_min"] = cat["quad_acc_rel"] * np.hypot(cat["quad_dra"], cat["quad_ddec"]) ** 2 / (4 * np.pi ** 2 * plx ** 3)
        cat["abs_g"] = cat["g"] + 5 * np.log10(plx / 100)
    ok = cat["status"] == "ok"
    extra, rule = {}, red_rule(cat)
    if "bp_rp" in cat:
        extra["red"] = cat["bp_rp"] > rule["bprp"]
    lpv = Path(xmatch) / "lpv.parquet"
    if not lpv.exists():  # all DR4 LPVs, not specific to a target list
        lpv = Path("data/xmatch/lpv.parquet")
    if lpv.exists():
        extra["lpv"] = cat["source_id"].isin(pd.read_parquet(lpv, columns=["source_id"])["source_id"])
    # outside this region they are detected at or below the normal rate, so there they only get a warning
    warn = pd.Series("", index=cat.index)
    for name, m in extra.items():
        m = (ok & m).fillna(False)
        sus = red_fakes(cat, name, m)
        cat.loc[sus, "flag"] = (cat.loc[sus, "flag"] + "," + name).str.lstrip(",")
        cat.loc[sus, "cls"] = "suspect"
        cat.loc[sus, "detected"] = False
        m = m.to_numpy(bool)
        warn = warn.where(~m, (warn + "," + name).str.lstrip(","))
    # injections (data/epoch_image/inject_nss_faint): fits of f < 0.1 companions are misplaced in >= 30 % of cases
    # below 60 mas, and land near 115 mas for f < 0.06 at 180 mas with the default seeds (not with --wide)
    faint = cat["detected"] & (cat["f"] < F_FAINT)
    for name, m in (("faint_close", faint & (cat["rho"] < FAINT_CLOSE)),
                    ("faint_wide", faint & (cat["rho"] > FAINT_WIDE) & (cat["f"] < FAINT_WIDE_F) & (cat["wide"].fillna("") == ""))):
        m = m.fillna(False).to_numpy(bool)
        warn = warn.where(~m, (warn + "," + name).str.lstrip(","))
    cat["warn"] = warn
    apply_gates(cat, xmatch)
    apply_range(cat, xmatch)
    nss = Path(xmatch) / "nss_orbit.parquet"
    if nss.exists():
        o = pd.read_parquet(nss, columns=["source_id", "solution_type", "period", "eccentricity", "significance"])
        o = o.sort_values("significance", ascending=False).drop_duplicates("source_id")
        cat = cat.merge(o[["source_id", "solution_type", "period", "eccentricity"]].rename(
            columns={"solution_type": "nss_type", "period": "nss_period"}), on="source_id", how="left")
        if "parallax" in cat:
            a_rel = (NSS_MTOT * (cat["nss_period"].astype(float) / 365.25) ** 2) ** (1 / 3) * cat["parallax"].where(cat["parallax"] > 0)
            cat["nss_rmax"] = a_rel * (1 + cat["eccentricity"].astype(float).fillna(0))
        cat = cat.drop(columns="eccentricity")
    return cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--sqlite"); ap.add_argument("--ecsv")
    ap.add_argument("--xmatch", default="data/xmatch", help="directory of nss_orbit.parquet (xmatch_nss.py) for this list")
    ap.add_argument("--wide", nargs=2, metavar=("FITS", "RULE_LIST"),
                    help="adopt ROOT/FITS/{lin,quad} wide-seed refits for the sources of RULE_LIST (scripts/wide_list.py lin)")
    a = ap.parse_args()
    cat = add_caches(build(a.list, a.root, a.wide), a.xmatch)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(a.out, index=False)
    if a.sqlite:
        Path(a.sqlite).unlink(missing_ok=True)
        with sqlite3.connect(a.sqlite) as db:
            cat.to_sql("pairs", db, index=False)
            db.execute("CREATE UNIQUE INDEX i_sid ON pairs(source_id)")
            db.execute("CREATE INDEX i_cls ON pairs(cls)")
    if a.ecsv:
        Table.from_pandas(cat[cat["status"] != "unfetched"]).write(a.ecsv, overwrite=True)
    print(cat["status"].value_counts().to_string())
    print(cat["cls"].value_counts().to_string())
    ok = cat["status"] == "ok"
    print(f"detected {cat['detected'].sum()} of {ok.sum()} fitted ({cat['detected'].sum() / max(ok.sum(), 1):.1%}); "
          f"quad chosen {np.sum(cat['model'] == 'quad')}")


if __name__ == "__main__":
    main()
