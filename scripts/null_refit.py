"""Are the NSS nulls that pass the q cut false alarms or real third stars? Refit them with LSF v2, whole mission and each half.

    uv run scripts/null_refit.py select    # -> selections/null_refit.ecsv
    uv run scripts/null_refit.py fetch     # epoch images from our mirror, and the same split at the median transit -> data/null_refit/{all,first,second}/images
    uv run scripts/null_refit.py fit [-j 3]
    uv run scripts/null_refit.py eval

kind: nss = nulls accepted by a map that did not include them (null_compare.crossval); pair = for each of them the nearest accepted target without an NSS
solution in (G, log rho, log f, log gain); low = the nearest low-RUWE star, accepted or not; bright = all low-RUWE stars at G < 6.
v1 values are those of the catalogue. Stars whose v1 fit used wide seeds get them here too.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
OUT, DATA = ROOT / "selections/null_refit.ecsv", ROOT / "data/null_refit"
PARTS = ("all", "first", "second")
SCALE = np.array([0.5, 0.1, 0.2, 0.15])  # G [mag] and dex: one unit of distance in the matching
KEEP = ["source_id", "tile", "g", "bp_rp", "ruwe", "hamp_rel", "ecl_lat", "wide", "model", "rho", "f", "dra", "ddec", "mu_ra", "mu_dec", "tref", "dchi2_win", "q", "nss_type", "nss_period"]


def select():
    import null_compare as NC
    import qvalue as Q
    cat, low = NC.load(ROOT / "data/catalogue/fullrun.parquet", ROOT / "data/catalogue/control.parquet")
    nss = Q.null_mask(cat)
    qn, _ = NC.crossval(cat, nss, low)
    x = lambda t: np.c_[t["g"], np.log10(t["rho"].clip(1, 1000)), np.log10(t["f"].clip(1e-4, 1)), np.log10(t["dchi2_win"].clip(1e-3))].astype(float) / SCALE  # noqa: E731
    hit = cat[nss]
    hit = hit[(qn["nss"] < NC.Q_DET) & (hit["rho"] <= NC.PAIR_MAX)]
    pairs = cat[cat["detected"] & ~nss & cat["nss_type"].isna()]
    o = [hit.assign(kind="nss", dist=0.0)]
    for kind, pool in (("pair", pairs), ("low", low[low["g"] >= 6])):
        X, free, idx, dist = x(pool), np.ones(len(pool), bool), [], []
        for r in x(hit):
            d = np.where(free, np.sqrt(((X - r) ** 2).sum(1)), np.inf)
            i = int(d.argmin()); free[i] = False; idx.append(i); dist.append(d[i])
        o.append(pool.iloc[idx].assign(kind=kind, dist=dist))
    o.append(low[low["g"] < 6].assign(kind="bright", dist=0.0))
    o = pd.concat(o)[["kind", "dist", *KEEP]].reset_index(drop=True)
    for c in ("wide", "nss_type"):
        o[c] = o[c].fillna("").astype(str)
    print(o.groupby("kind")[["g", "rho", "f", "dchi2_win", "dist"]].median().round(3).join(o.groupby("kind").size().rename("n")).to_string())
    Table.from_pandas(o).write(OUT, overwrite=True)


def split(src, base):
    """transits up to the median one and after it, as two files in base/{first,second}/images"""
    t = pq.read_table(src)
    tid = t["transit_id"].to_numpy()
    for part, m in (("first", tid <= np.median(tid)), ("second", tid > np.median(tid))):
        d = base / part / "images"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(t.filter(pa.array(m)), d / src.name)


def fetch():
    from full_run import from_mirror
    bad = []
    for r in Table.read(OUT):
        sid = int(r["source_id"])
        bad += from_mirror(str(r["tile"]), [sid], DATA / "all/images")
        src = DATA / f"all/images/{sid}.parquet"
        if src.exists():
            split(src, DATA)
    print("missing:", bad)


def fit(j):
    import fit_jobs
    import lsf
    assert lsf.lsf_version().startswith("v2"), lsf.lsf_version()
    cache, jobs = fit_jobs.colours(), []
    for part in PARTS:
        dirs = {m: DATA / part / m for m in ("lin", "quad")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        (DATA / part / "LSF").write_text(lsf.lsf_version() + "\n")
        for r in Table.read(OUT):
            sid, img = int(r["source_id"]), DATA / f"{part}/images/{r['source_id']}.parquet"
            due = {m: d for m, d in dirs.items() if not (d / f"{sid}_joint.ecsv").exists()}
            if due and img.exists():
                lib = ROOT / "data/epoch_image" / ("templates_all" if r["g"] < 11 else "templates_faint_all")
                jobs.append((img, lib, due, ["--noplot"] + (["--wide"] if r["wide"] else []), sid))
    t0, n = time.time(), 0
    with ThreadPoolExecutor(j) as ex:
        for job, code in zip(jobs, ex.map(lambda x: fit_jobs.run(*x, cache), jobs)):
            n += 1
            if code or n % 50 == 0:
                print(f"{n}/{len(jobs)} {time.time() - t0:.0f} s" + (f" FAILED {job[0]}" if code else ""), flush=True)


NEAR, F_RATIO, EQUAL = 20.0, 2.0, 0.6  # a companion stays: positions within NEAR mas, flux ratios within F_RATIO; above f = EQUAL also the swapped pair


def read_fits(base, sids):
    """as the catalogue: quadratic model if chi2 drops by more than 0.5 per window"""
    from ingest import read_fit
    rows = {}
    for sid in map(int, sids):
        x = [base / m / f"{sid}_joint.ecsv" for m in ("lin", "quad")]
        if not all(p.exists() for p in x):
            continue
        a, b = ({k: float(v) if v not in ("", '""') else np.nan for k, v in read_fit(p).items()} for p in x)
        c = b if (a["chi2"] - b["chi2"]) / a["n_win"] > 0.5 else a
        rows[sid] = dict(ra=c["dra*"], dec=c["ddec"], mra=c["mu_ra*"], mdec=c["mu_dec"], ara=c.get("acc_ra*", 0.0), adec=c.get("acc_dec", 0.0), f=c["f"],
                         t=c["tref"], rho=c["rho"], n_win=c["n_win"], gain=(c["chi2_single"] - c["chi2"]) / c["n_win"])
    return pd.DataFrame.from_dict(rows, orient="index")


def load(part):
    return read_fits(DATA / part, Table.read(OUT)["source_id"])


def shift(a, b, mu):
    """distance of the companions of two fits, brought to the same epoch with the motion of the fit mu, and whether the flux ratios agree"""
    dt = b["t"] - a["t"]
    x, y = a["ra"] + mu["mra"] * dt, a["dec"] + mu["mdec"] * dt
    d, m = np.hypot(b["ra"] - x, b["dec"] - y), np.hypot(b["ra"] + x, b["dec"] + y)
    swap = (a["f"] > EQUAL) & (b["f"] > EQUAL)
    return np.where(swap, np.minimum(d, m), d), np.abs(np.log(a["f"].clip(1e-6) / b["f"].clip(1e-6))) < np.log(F_RATIO)


def table():
    s = Table.read(OUT).to_pandas().set_index("source_id")
    v1 = s.rename(columns=dict(dra="ra", ddec="dec", mu_ra="mra", mu_dec="mdec", tref="t"))
    p = {k: load(k) for k in PARTS}
    idx = s.index[s.index.isin(p["all"].index) & s.index.isin(p["first"].index) & s.index.isin(p["second"].index)]
    s, v1, p = s.loc[idx], v1.loc[idx], {k: v.loc[idx] for k, v in p.items()}
    s["d_v2"], fv = shift(v1, p["all"], p["all"])
    s["d_half"], fh = shift(p["first"], p["second"], p["all"])
    s["gain2"], s["rho2"], s["f2"] = p["all"]["gain"], p["all"]["rho"], p["all"]["f"]
    s["stays_v2"] = (s["d_v2"] < NEAR) & fv & (s["gain2"] > 0.5 * s["dchi2_win"])
    s["stays_half"] = (s["d_half"] < NEAR) & fh
    s["stays"] = s["stays_v2"] & s["stays_half"]
    return s


def evaluate():
    s = table()
    s["library"] = np.where(s["g"] < 11, "bright", "faint")
    s["range"] = np.where(s["rho"] < 40, "< 40", "40-250")
    s["ratio"] = s["gain2"] / s["dchi2_win"]
    for by in (["library", "range"], ["library", "range", pd.cut(s["f"], [0, 0.1, 1.01]).rename("f_bin")]):
        g = s[s["kind"] != "bright"].groupby([*by, "kind"], observed=True)
        print(g[["stays_v2", "stays_half", "stays"]].mean().round(2).join(g[["d_v2", "d_half", "ratio"]].median().round(2)).join(g.size().rename("n")).to_string(), "\n")
    s.drop(columns=["tile"]).reset_index().to_parquet(DATA / "eval.parquet", index=False)
    b = s[s["kind"] == "bright"].sort_values("g")
    print(b[["g", "bp_rp", "rho", "f", "dchi2_win", "rho2", "f2", "gain2", "d_half"]].round(2).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit(int(sys.argv[3]) if "-j" in sys.argv else 3)
    else:
        {"select": select, "fetch": fetch, "eval": evaluate}[cmd]()
