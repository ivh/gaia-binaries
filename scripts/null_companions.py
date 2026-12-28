"""NSS nulls that are real pairs: third stars at 40-250 mas, confirmed in both halves of the mission. They are taken out of the null sample of the q map.

    uv run scripts/null_companions.py CAT.parquet CONTROL.parquet ROOT OUT.ecsv [--work data/null_companions] [-j 3]

Candidates are the NSS nulls that pass (five folds) either the map of the other NSS nulls or the map of the catalogue, which also uses the low-RUWE nulls of CONTROL. With the first rule alone,
real third stars that only the second one admits would count as its false alarms. The transits up to the median one and after it are fitted separately. A
companion is confirmed if both halves and the full fit agree (positions within NEAR mas at the same epoch, flux ratios within F_RATIO) and each half keeps
half of the gain per window. Below 40 mas nothing is taken out: errors of the LSF width look like a close pair in both halves. Validation: null_refit.py
(false companions of low-RUWE stars, matched pairs). OUT lists all candidates; it belongs to one generation of fits, like the wide lists.
"""
import argparse
import shutil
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
import qvalue as Q  # noqa: E402
from ingest import NEAR_FLOOR_RHO, PAIR_MAX, Q_DET, read_fit  # noqa: E402

K, SEED = 5, 1
NEAR, F_RATIO, EQUAL = 20.0, 2.0, 0.6  # above f = EQUAL the two stars may be swapped
HALVES = ("first", "second")
SHAPE = {"ra": "dra", "dec": "ddec", "mra": "mu_ra", "mdec": "mu_dec", "f": "f", "t": "tref", "gain": "dchi2_win"}  # names in the catalogue


def split(src, base):
    """transits up to the median one and after it, as two files in base/{first,second}/images"""
    t = pq.read_table(src)
    tid = t["transit_id"].to_numpy()
    for part, m in zip(HALVES, (tid <= np.median(tid), tid > np.median(tid))):
        d = base / part / "images"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(t.filter(pa.array(m)), d / src.name)


def read_fits(base, sids):
    """as the catalogue: quadratic model if chi2 drops by more than 0.5 per window"""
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


def shift(a, b, mu):
    """distance of the companions of two fits, brought to the same epoch with the motion of the fit mu, and whether the flux ratios agree"""
    dt = b["t"] - a["t"]
    x, y = a["ra"] + mu["mra"] * dt, a["dec"] + mu["mdec"] * dt
    d, m = np.hypot(b["ra"] - x, b["dec"] - y), np.hypot(b["ra"] + x, b["dec"] + y)
    swap = (a["f"] > EQUAL) & (b["f"] > EQUAL)
    return np.where(swap, np.minimum(d, m), d), np.abs(np.log(a["f"].clip(1e-6) / b["f"].clip(1e-6))) < np.log(F_RATIO)


def confirmed(full, first, second):
    """fits as from read_fits, same index"""
    ok = np.minimum(first["gain"], second["gain"]).to_numpy() > 0.5 * full["gain"].to_numpy()
    for a, b in ((first, second), (first, full), (second, full)):
        d, f = shift(a, b, full)
        ok &= (d < NEAR) & np.asarray(f)
    return ok


def candidates(cat, low):
    """low: rows of the low-RUWE nulls. For the second map all nulls that pass the first count as companions: the most lenient it can become."""
    null = Q.null_mask(cat)
    fold, q = np.random.default_rng(SEED).integers(0, K, len(cat)), np.ones(len(cat))
    for k in range(K):
        m = null & (fold == k)
        q[m] = Q.qvalues(Q.with_edges(Q.make(cat, null=null & (fold != k))), *(cat.loc[m, c] for c in ("g", "rho", "f", "dchi2_win")))
    clean, fold_low = null & ~(q < Q_DET), np.random.default_rng(SEED).integers(0, K, len(low))
    for k in range(K):
        m = null & (fold == k)
        maps = Q.with_edges(Q.catalogue_maps(cat, low[fold_low != k], null & (fold != k), clean & (fold != k))[0])
        q[m] = np.minimum(q[m], Q.qvalues(maps, *(cat.loc[m, c] for c in ("g", "rho", "f", "dchi2_win"))))
    return cat[null & (q < Q_DET) & cat["rho"].between(NEAR_FLOOR_RHO, PAIR_MAX)]


def fit(s, root, work, j):
    import fit_jobs
    from full_run import from_mirror, library
    from lsf import fit_version
    mark = Path(root) / "fits/LSF"
    if not mark.exists() or mark.read_text().strip() != fit_version():
        sys.exit(f"{root}: fits made with another LSF than the present one")
    cache, jobs = fit_jobs.colours(), []
    for r in s.itertuples():
        name = f"{r.source_id}.parquet"
        img = Path(root) / "images" / r.tile / name
        if not img.exists():
            from_mirror(r.tile, [r.source_id], work / "images")
            img = work / "images" / name
        if not img.exists():
            sys.exit(f"no epoch images of {r.source_id}")
        split(img, work)
        for part in HALVES:
            dirs = {m: work / part / m for m in ("lin", "quad")}
            for d in dirs.values():
                d.mkdir(parents=True, exist_ok=True)
            jobs.append((work / part / "images" / name, library(r.g), dirs, ["--noplot", f"--g={r.g}"] + (["--wide"] if r.wide else []), r.source_id))
    t0 = time.time()
    with ThreadPoolExecutor(j) as ex:
        bad = [str(x[0]) for x, code in zip(jobs, ex.map(lambda x: fit_jobs.run(*x, cache), jobs)) if code]
    print(f"{len(jobs)} fits, {time.time() - t0:.0f} s, failed: {bad}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cat"); ap.add_argument("control"); ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--work", type=Path, default=Path("data/null_companions")); ap.add_argument("-j", type=int, default=3)
    a = ap.parse_args()
    cat, low = pd.read_parquet(a.cat), pd.read_parquet(a.control)
    s = candidates(cat, low[Q.low_ruwe_mask(low) & ~low["source_id"].isin(cat["source_id"])])
    if a.work.exists():  # halves of an earlier generation must not be mixed in
        sys.exit(f"{a.work} exists: remove it or choose another --work")
    fit(s.assign(wide=s["wide"].fillna("")), a.root, a.work, a.j)
    full = s.set_index("source_id")[list(SHAPE.values())].set_axis(list(SHAPE), axis=1).astype(float)
    half = [read_fits(a.work / p, full.index) for p in HALVES]
    both = half[0].index.intersection(half[1].index)
    s = s.set_index("source_id")[["g", "rho", "f", "dchi2_win"]].assign(confirmed=False)
    s.loc[both, "confirmed"] = confirmed(full.loc[both], *(h.loc[both] for h in half))
    Table.from_pandas(s.reset_index()).write(a.out, overwrite=True)
    for part in HALVES:
        shutil.rmtree(a.work / part / "images")
    print(f"{s['confirmed'].sum()} of {len(s)} NSS nulls that pass have a confirmed companion -> {a.out}")


if __name__ == "__main__":
    main()
