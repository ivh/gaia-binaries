"""Completeness of scripts/fit_1d.py at G = 13-19.5 from injected companions, with false alarms from cleaned nulls.

    uv run scripts/faint_inject.py run [-j 3]     # injections -> data/faint/inject/, resumable per star
    uv run scripts/faint_inject.py report         # needs the null fits (faint_candidates.py nulls, red) and split_nulls.ecsv, split_red.ecsv (faint_split.py)

Hosts, none of them used for the LSF: single stars of the template fields with BP-RP < 1.7 and a harmonic amplitude above the median of their field and magnitude, and the red nulls of faint_red.py. One companion per fit,
rho = 40-250 mas and f = 0.05-1, both continuous (uniform in the logarithm), up to 10 mas/yr of motion, drawn with the uncorrected v2 LSF and with Poisson noise. Criteria as for G < 13: right = position within 30 % of
rho (mirror allowed) and f within a factor 1.65. A detection requires fitted rho = 40-250 mas and gain above faint_split.threshold (3 % nominal allowance). Hosts confirmed as pairs are left out.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from astropy.table import Table, vstack

sys.path.insert(0, str(Path(__file__).parent))
import fit_1d as F  # noqa: E402
import lsf_1d as M  # noqa: E402

OUT = M.OUT / "inject"
BINS = {"G 14": (13.0, 14.6), "G 16": (15.6, 16.4), "G 18": (17.7, 18.3), "G 19": (19.0, 19.5), "red, G < 15": (13.0, 15.0), "red, G 15-17": (15.0, 17.0)}
NHOST, NEACH = 120, 3
RHO, RATIO = [40, 50, 70, 100, 160, 250], [0.05, 0.1, 0.2, 0.4, 1.0]


def hosts():
    o = []
    for f in sorted((M.OUT / "fields").glob("*.ecsv")):
        t = Table.read(f); t = Table({k: np.ma.filled(t[k].astype(float), np.nan) if k != "source_id" else t[k] for k in ("source_id", "g", "bp_rp", "ruwe", "mp", "hamp")}); t["where"] = f.stem
        ok = (t["g"] > 13) & (t["g"] < 19.6) & (t["ruwe"] < 1.12) & (t["mp"] == 0) & np.isfinite(t["bp_rp"])
        for m in range(13, 20):  # the median of lsf_1d.singles was taken in 1-mag bins
            q = t[ok & (t["g"] >= m) & (t["g"] < m + 1)]
            if len(q):
                o.append(q[(q["hamp"] >= np.nanmedian(q["hamp"])) & (q["bp_rp"] < 1.7)])
    t = vstack(o)["source_id", "g", "bp_rp", "where"]; r = Table.read(M.ROOT / "selections/faint_red.ecsv"); r = r[r["role"] == "null"]["source_id", "g", "bp_rp"]; r["where"] = "red"; rng = np.random.default_rng(5); o = []
    for b, (lo, hi) in BINS.items():
        x = r if b.startswith("red") else t; x = x[(x["g"] > lo) & (x["g"] < hi)]; x = x[rng.permutation(len(x))][:NHOST]; x["bin"] = b; o.append(x)
    return vstack(o)


def inject(o, lib, rho, f, rng):
    pa, mu, mpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 10), rng.uniform(0, 2 * np.pi); p = [rho * np.sin(pa), rho * np.cos(pa), mu * np.sin(mpa), mu * np.cos(mpa)]
    T = lib.profiles(o); V = M.variance(o["P"], M.rate(o["G"])); x0, flux = M.single(T, lib.x, o["X"], o["P"], V)[:2]; t, th = o["year"] - F.TREF, np.deg2rad(o["th"]); w = (p[0] + p[2] * t) * np.sin(th) + (p[1] + p[3] * t) * np.cos(th)
    c = f * np.clip(flux, 0, None)[:, None] * M.look(T, lib.x[0], lib.x[1] - lib.x[0], np.nan_to_num(o["X"] - (x0 + w)[:, None], nan=1e4)); return o | dict(P=o["P"] + rng.poisson(np.clip(c, 0, None)), G=o["G"] - 2.5 * np.log10(1 + f)), p


def work(job):
    from faint_split import rows
    where, stars = job; os.nice(10); lib, draw, n = M.LSF1D(), M.LSF1D(M.V2), 0; data = {}
    if where != "red":  # one read of the field
        import pyarrow.compute as pc
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pq.read_table(M.OUT / "fields" / f"{where}.parquet")
        for r in t.filter(pc.is_in(t["source_id"], pa.array([s["id"] for s in stars]))).to_pylist():
            data.setdefault(r["source_id"], []).append(r)
    for s in stars:
        fn = OUT / f"{s['id']}.json"
        if fn.exists() and json.loads(fn.read_text())["sig"] == F.signature():
            continue
        o = M.rows_to_windows(data.get(s["id"], []) if where != "red" else rows("red", s["id"], None), {s["id"]: s["g"]}, {s["id"]: s["c"]}); res, rng = [], np.random.default_rng(s["id"] % 2**32)
        for _ in range(NEACH if len(o["src"]) >= 100 else 0):
            rho, f = np.exp(rng.uniform(np.log(40), np.log(250))), np.exp(rng.uniform(np.log(0.05), 0)); q, p = inject(o, draw, rho, f, rng)
            # a pair is brighter than its primary: the LSF is taken at the total magnitude, as for a real target
            st = F.Star(q, lib); r = F.row(st, "linear", F.fit(st, ("linear",))["linear"]); res.append(dict(host=s["id"], bin=s["bin"], g=s["g"], c=s["c"], rho_true=rho, f_true=f, dra_true=p[0], ddec_true=p[1]) | {k: float(v) for k, v in r.items() if k != "model"})
        fn.write_text(json.dumps(dict(sig=F.signature(), fits=res))); n += 1
    return where, n


def run(j):
    OUT.mkdir(parents=True, exist_ok=True); t, jobs, t0 = hosts(), {}, time.time()
    for r in t:
        jobs.setdefault(str(r["where"]), []).append(dict(id=int(r["source_id"]), g=float(r["g"]), c=float(r["bp_rp"]), bin=str(r["bin"])))
    jobs = [(w, v[i::len(v) // 25 + 1]) for w, v in jobs.items() for i in range(len(v) // 25 + 1)]; print({b: int((t["bin"] == b).sum()) for b in BINS}, "hosts,", NEACH, "companions each", flush=True)
    with Pool(j) as p:
        for where, n in p.imap_unordered(work, jobs, chunksize=1):
            print(where, n, "stars", f"{time.time() - t0:.0f} s", flush=True)


def report():
    import pandas as pd
    from faint_split import nulls, threshold
    x = [json.loads(f.read_text()) for f in OUT.glob("*.json")]; t = pd.DataFrame([r for y in x if y["sig"] == F.signature() for r in y["fits"]]); null = nulls(); t = t[~t.host.isin(null[null.confirmed].id)].copy()
    d = np.minimum(np.hypot(t.dra - t.dra_true, t.ddec - t.ddec_true), np.hypot(t.dra + t.dra_true, t.ddec + t.ddec_true)); t["d"] = d; t["right"] = (d < 0.3 * t.rho_true) & (np.abs(np.log(t.f / t.f_true)) < 0.5)
    clean = null[~null.confirmed]
    alarms = sum(r.gain > threshold(clean.drop(i), r.g, r.c, r.rho, r.f)
                 for i, r in clean[clean.rho.between(40, 250)].iterrows())
    print(f"Leave-one-out at 40-250 mas: {alarms}/{len(clean)} ({alarms/len(clean):.2%}), {null.confirmed.sum()} confirmed pairs excluded")
    t["thr"] = [threshold(null, *k) for k in zip(t.g - 2.5 * np.log10(1 + t.f_true), t.c, t.rho, t.f)]
    t["det"] = (t.gain > t.thr) & t.rho.between(40, 250)
    t["ok"] = t.right & t.det; t["pull"] = d / np.hypot(t.e_dra, t.e_ddec); t["r"], t["q"] = pd.cut(t.rho_true, RHO), pd.cut(t.f_true, RATIO, include_lowest=True)
    for b in BINS:
        y = t[t.bin == b]; k = y[y.ok]; print(f"\n{b}: {len(y)} injections, detected and right {y.ok.mean():.0%}, detected but wrong {(y.det & ~y.right).mean():.0%}; position error median {k.d.median():.1f} mas = {k.pull.median() / 0.83:.1f} x formal, f/f_true {(k.f / k.f_true).median():.2f} (scatter {1.48 * np.log(k.f / k.f_true).abs().median():.0%} = {1.48 * ((k.f - k.f_true) / k.e_f).abs().median():.1f} x formal)")
        print((100 * y.pivot_table(index="r", columns="q", values="ok", observed=False)).round(0).to_string(float_format="%.0f"))
    t.drop(columns=["r", "q"]).to_csv(M.OUT / "inject.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["run", "report"]); ap.add_argument("-j", type=int, default=3); a = ap.parse_args()
    run(a.j) if a.what == "run" else report()
