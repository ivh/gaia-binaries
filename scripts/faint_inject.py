"""False alarms and completeness of scripts/fit_1d.py at G = 14, 16, 18 and 19.3, on single stars of the template fields.

    uv run scripts/faint_inject.py run [-j 3]     # nulls and injections -> data/faint/inject/, resumable per star
    uv run scripts/faint_inject.py report
    either with --part N: the same for every N-th star, in data/faint/inject_N/

Nulls: RUWE < 1.2, no multiple peaks, BP-RP < 1.7, and a harmonic amplitude above the median of their field and magnitude; the LSF was built from the other half. Some are real pairs, so the thresholds are upper limits.
Injections: one companion per fit, drawn with the uncorrected v2 LSF (the fit uses the 1-D one), with Poisson noise and up to 10 mas/yr of motion. Criteria as for G < 13: found = position within 30 % of rho
(mirror allowed) and f within a factor 1.65; detected = gain above that of 3 % of the nulls of the same magnitude, with separate thresholds for fitted f below and above 0.1.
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
BINS = {14: (13.4, 14.6), 16: (15.6, 16.4), 18: (17.7, 18.3), 19: (19.0, 19.5)}
RHO, RATIO, NNULL, NINJ = (40, 60, 90, 130, 200), (0.1, 0.25, 0.5, 0.9), 240, 480


def sample():
    o = []
    for f in sorted((M.OUT / "fields").glob("*.ecsv")):
        t = Table.read(f); t = Table({k: np.ma.filled(t[k].astype(float), np.nan) if k != "source_id" else t[k] for k in ("source_id", "g", "bp_rp", "ruwe", "mp", "hamp")}); t["field"] = f.stem
        for b, (lo, hi) in BINS.items():
            s = t[(t["g"] > lo) & (t["g"] < hi) & (t["ruwe"] < 1.12) & (t["mp"] == 0) & (t["bp_rp"] < 1.7)]
            for m in range(13, 20):  # the median of lsf_1d.singles was taken in 1-mag bins
                q = t[(t["g"] >= m) & (t["g"] < m + 1) & (t["g"] > 13) & (t["g"] < 19.6) & (t["ruwe"] < 1.12) & (t["mp"] == 0) & np.isfinite(t["bp_rp"])]
                k = s[(s["g"] >= m) & (s["g"] < m + 1) & (s["hamp"] >= (np.nanmedian(q["hamp"]) if len(q) else 9))]; k["bin"] = b
                if len(k):
                    o.append(k)
    t = vstack(o); rng = np.random.default_rng(5); return vstack([t[t["bin"] == b][rng.permutation((t["bin"] == b).sum())[:NNULL]] for b in BINS])


def inject(o, lib, rho, f, rng):
    pa, mu, mpa = rng.uniform(0, 2 * np.pi), rng.uniform(0, 10), rng.uniform(0, 2 * np.pi); p = [rho * np.sin(pa), rho * np.cos(pa), mu * np.sin(mpa), mu * np.cos(mpa)]
    T = lib.profiles(o); V = M.variance(o["P"], M.rate(o["G"])); x0, flux = M.single(T, lib.x, o["X"], o["P"], V)[:2]; t, th = o["year"] - F.TREF, np.deg2rad(o["th"]); w = (p[0] + p[2] * t) * np.sin(th) + (p[1] + p[3] * t) * np.cos(th)
    c = f * np.clip(flux, 0, None)[:, None] * M.look(T, lib.x[0], lib.x[1] - lib.x[0], np.nan_to_num(o["X"] - (x0 + w)[:, None], nan=1e4)); return o | dict(P=o["P"] + rng.poisson(np.clip(c, 0, None)), G=o["G"] - 2.5 * np.log10(1 + f)), p


def field(job):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    name, stars = job[:2]; globals().update(OUT=job[2]); os.nice(10); t = pq.read_table(M.OUT / "fields" / f"{name}.parquet"); t = t.filter(pc.is_in(t["source_id"], pa.array([s["id"] for s in stars]))).to_pylist(); lib, draw = M.LSF1D(), M.LSF1D(M.V2); n = 0
    for s in stars:
        fn = OUT / f"{s['id']}.json"
        if fn.exists():
            continue
        o = M.rows_to_windows([r for r in t if r["source_id"] == s["id"]], {s["id"]: s["g"]}, {s["id"]: s["c"]})
        if len(o["src"]) < 100:
            continue
        res, rng = [], np.random.default_rng(s["id"] % 2**32)
        for rho, f in [(0, 0), *s["cells"]]:
            q, p = inject(o, draw, rho, f, rng) if rho else (o, [0] * 4)
            # a pair is brighter than its primary: the LSF is taken at the total magnitude, as for a real target
            st = F.Star(q, lib); r = F.row(st, "linear", F.fit(st, ("linear",))["linear"]); res.append(dict(bin=s["bin"], field=name, g=s["g"], rho_true=rho, f_true=f, dra_true=p[0], ddec_true=p[1]) | {k: float(v) for k, v in r.items() if k != "model"})
        fn.write_text(json.dumps(res)); n += 1
    return name, n


def run(j, part=1):
    OUT.mkdir(parents=True, exist_ok=True); t = sample(); rng = np.random.default_rng(6); jobs = {}; cells = [(r, f) for r in RHO for f in RATIO]
    for b in BINS:
        s = t[t["bin"] == b]; n = len(s); c = [cells[i % 20] for i in range(NINJ)]; c = [c[i] for i in rng.permutation(NINJ)]
        for i, r in list(enumerate(s))[::part]:
            jobs.setdefault(r["field"], []).append(dict(id=int(r["source_id"]), g=float(r["g"]), c=float(r["bp_rp"]), bin=b, cells=c[i::n]))
        print(f"G {b}: {n} nulls, {NINJ} injections", flush=True)
    t0 = time.time()
    with Pool(j) as p:
        for name, n in p.imap_unordered(field, [(*x, OUT) for x in sorted(jobs.items(), key=lambda x: -len(x[1]))], chunksize=1):
            print(name, n, "stars", f"{time.time() - t0:.0f} s", flush=True)


def report():
    import pandas as pd
    t = pd.DataFrame([r for f in OUT.glob("*.json") for r in json.loads(f.read_text())]); null, inj = t[t.rho_true == 0], t[t.rho_true > 0].copy(); inj["thr"] = 0.0
    for b in BINS:
        n = null[null.bin == b]; thr = [np.quantile(np.where((n.f < 0.1) == z, n.gain, 0), 1 - 0.015) for z in (False, True)]
        far = n[(n.gain > np.where(n.f < 0.1, thr[1], thr[0]))]; m = inj.bin == b; inj.loc[m, "thr"] = np.where(inj[m].f < 0.1, thr[1], thr[0])
        print(f"G {b}: {len(n)} nulls, gain median {n.gain.median():.3f}, 90 % {n.gain.quantile(.9):.3f}, max {n.gain.max():.2f}; thresholds f > 0.1: {thr[0]:.2f}, f < 0.1: {thr[1]:.2f}; false alarms at 40-250 mas: {far.rho.between(40, 250).sum()}")
    d = np.minimum(np.hypot(inj.dra - inj.dra_true, inj.ddec - inj.ddec_true), np.hypot(inj.dra + inj.dra_true, inj.ddec + inj.ddec_true)); inj["d"] = d; inj["found"] = (d < 0.3 * inj.rho_true) & (np.abs(np.log(inj.f / inj.f_true)) < 0.5); inj["det"] = inj.gain > inj.thr; inj["ok"] = inj.found & inj.det
    for b in BINS:
        x = inj[inj.bin == b]; print(f"\nG {b}: {len(x)} injections; detected and right [%], rows rho, columns f"); print((100 * x.pivot_table(index="rho_true", columns="f_true", values="ok")).round(0).to_string(float_format="%.0f"))
        k = x[x.ok]; print(f"   all {x.ok.mean():.0%}, detected but wrong {(x.det & ~x.found).mean():.0%}; position error median {k.d.median():.1f} mas, formal {np.hypot(k.e_dra, k.e_ddec).median():.2f}, ratio {(k.d / np.hypot(k.e_dra, k.e_ddec)).median():.2f} (0.8 expected); f/f_true {(k.f / k.f_true).median():.2f}")
    t.to_csv(M.OUT / f"{OUT.name}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["run", "report"]); ap.add_argument("-j", type=int, default=3); ap.add_argument("--part", type=int, default=1); a = ap.parse_args()
    if a.part > 1:
        OUT = M.OUT / f"inject_{a.part}"
    run(a.j, a.part) if a.what == "run" else report()
