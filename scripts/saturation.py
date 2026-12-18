"""Saturated and mixed-gate windows in the epoch images: how many fits contain them, and do they matter?

    uv run scripts/saturation.py count LIST.ecsv ROOT OUT.parquet [-j 8]      (cheap: gate columns only, ~5 ms per source)
    uv run scripts/saturation.py refit OUT.parquet CATALOGUE ROOT DIR [-n 25] [-j 8]
    uv run scripts/saturation.py sample OUT.parquet CATALOGUE LIST.ecsv
    uv run scripts/saturation.py test LIST.ecsv ROOT DIR [-j 8]
    uv run scripts/saturation.py report DIR

Saturation: all gates share one flux zero point (ZP, +-1 %) until the window should collect about 3e6 electrons; above that
flux is missing (17 % at 3-3.5e6, 40 % at 8e6) and the core is flattened, like a close near-equal pair. The expected flux
follows from G and the gate, so `count` needs no samples.
Gate flags (DR4 data model, epoch_image.gates): bits 0-3 gate, 4 affected by a gate release, 5 several gates in the window,
6 gate differs from the on-board table, 7 gate reconstructed on ground (negative in a signed byte). lsf.read_windows drops
only bit 6 (ids >= 64); windows with bits 4, 5 or 7 are fitted with an LSF for a single gate, or without a gate term.

`refit` takes, per G range, the -n detections with most affected windows and -n random affected sources, and fits each with
the current code and (all) all windows, (nosat) without saturated ones, (strict) also without gate flags, so that the
differences are due to the windows alone. ROOT is only read.
`sample` draws random detections with 1-5 % affected windows (frozen in selections/gate_test.ecsv), and `test` fits them with (all),
(strict) and (random), which drops as many good windows at random instead: the scatter expected from losing windows at all.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
ZP = 18.12                # G + 2.5 log10(window flux [e-] / TDI lines)
LINES = {4: 16, 7: 128, 8: 256, 9: 512, 10: 1024, 11: 2048, 12: 2900, 0: 4494}
E_SAT = 3e6
GBINS = [0, 7, 8, 9, 10, 11, 11.5, 13.1]
LUT = np.full(16, np.nan); LUT[list(LINES)] = list(LINES.values())
VARIANTS = ("all", "nosat", "strict")
TEST_VARIANTS = ("all", "strict", "random")
TEST_BINS = ((0.01, 0.02, 40), (0.02, 0.03, 35), (0.03, 0.05, 45))   # share of affected windows, number of stars


def expected(g, gate):
    """expected electrons in a window for the gate at its central sample"""
    return 10 ** (0.4 * (ZP - g)) * LUT[np.asarray(gate, int) & 15]


def keep(variant, g, gate):
    sat, flag = expected(g, gate) > E_SAT, (np.asarray(gate, int) & 0xB0) > 0
    if variant == "random":
        good = np.flatnonzero(~(sat | flag)); out = np.ones(len(sat), bool)
        out[np.random.default_rng(1).choice(good, int((sat | flag).sum()), replace=False)] = False
        return out
    return ~sat if variant == "nosat" else ~sat & ~flag if variant == "strict" else np.ones_like(sat, bool)


def count_one(job):
    sid, g, path = job
    import pyarrow.parquet as pq
    import lsf as L
    t = pq.read_table(path, columns=["transit_id", "g_class", "gates", "n_samp_al", "sample_pos_al"])
    tid = t["transit_id"].to_numpy(); ok = (t["g_class"].to_numpy() <= 1) & (np.array([L.transit_rev(int(x)) for x in tid]) >= L.REV_MIN)
    gates = np.array([L.arr(x)[2:10] for x in t["gates"].to_pylist()], float)[ok]
    # CCDs without a window (e.g. AF9 in row 4) carry gate 0
    there = np.array([(L.arr(n)[2:10] > 0) & np.isfinite(L.arr(x)[2:10]) for n, x in zip(t["n_samp_al"].to_pylist(), t["sample_pos_al"].to_pylist())])[ok]
    tid = tid[ok]
    if not len(gates):
        return dict(source_id=sid, g=g, n_win=0)
    used = there & np.isfinite(gates) & (gates < 64)
    gi = np.where(used, np.nan_to_num(gates), 0).astype(int)
    e = np.where(used, expected(g, gi), np.nan)
    sat = e > E_SAT
    return dict(source_id=sid, g=g, n_win=int(used.sum()), n_tr=len(tid), n_sat=int(sat.sum()), n_sat_tr=int(sat.any(axis=1).sum()),
                n_2p5=int((e > 2.5e6).sum()), n_multi=int((used & (gi & 32 > 0)).sum()), n_release=int((used & (gi & 16 > 0)).sum()), n_ground=int((used & (gi < 0)).sum()),
                n_bad=int((used & (sat | (gi & 0xB0 > 0))).sum()),
                e_max=float(np.nanmax(e)) if np.isfinite(e).any() else np.nan)


def image(root, tile, sid):
    return Path(root) / "images" / str(tile) / f"{sid}.parquet"


def count(a):
    from astropy.table import Table
    t = Table.read(a.list)
    jobs = [(int(r["source_id"]), float(r["g"]), image(a.root, r["tile"], int(r["source_id"]))) for r in t]
    have = [j for j in jobs if j[2].exists()]
    print(f"{len(have)} of {len(jobs)} sources have images")
    with ProcessPoolExecutor(a.j) as ex:
        d = pd.DataFrame(ex.map(count_one, have, chunksize=200))
    d["tile"] = d["source_id"].map({int(r["source_id"]): str(r["tile"]) for r in t})
    d.to_parquet(a.out, index=False)
    d["bin"] = pd.cut(d["g"], GBINS, right=False)
    b = d.groupby("bin", observed=True)
    pct = lambda c: (100 * b[c].sum() / b.n_win.sum()).round(2)
    over = lambda c, f: b.apply(lambda x: (x[c] > f * x.n_win).sum())
    print(pd.DataFrame(dict(sources=b.size(), sat_src=b.n_sat.agg(lambda v: (v > 0).sum()), sat_pct=pct("n_sat"), sat_over5=over("n_sat", 0.05), sat_over20=over("n_sat", 0.2),
                            multi_pct=pct("n_multi"), release_pct=pct("n_release"), ground_pct=pct("n_ground"),
                            bad_src=b.n_bad.agg(lambda v: (v > 0).sum()), bad_over5=over("n_bad", 0.05), bad_over20=over("n_bad", 0.2))).to_string())


def fit_one(job):
    """one joint_fit run in its own process; the target is a symlink in DIR, so nothing is written to ROOT"""
    sid, g, path, out, variant, quad, wide = job
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out / f"{sid}_joint.ecsv").exists():
        return
    link = out / Path(path).name
    if not link.is_symlink():
        link.symlink_to(Path(path).resolve())
    cmd = [sys.executable, __file__, "_fit", str(g), variant, str(link)] + ["--quad"] * quad + ["--wide"] * wide
    env = os.environ | {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")} | {"NUMPY_MADVISE_HUGEPAGE": "0"}
    with open(out / f"{sid}.log", "w") as fh:
        subprocess.run(["nice", "-n", "15"] + cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    link.unlink()


def _fit(argv):
    import runpy
    import lsf as L
    g, variant, target = float(argv[0]), argv[1], argv[2]
    if variant != "all":
        read = L.read_windows

        def filtered(fn, **k):
            ws = read(fn, **k)
            return [w for w, ok in zip(ws, keep(variant, g, [w["gate"] for w in ws])) if ok] if str(fn) == target else ws
        L.read_windows = filtered
    lib = "data/epoch_image/templates_all" if g < 11 else "data/epoch_image/templates_faint_all"
    sys.argv = ["joint_fit.py", target, lib, "--noplot"] + argv[3:]
    runpy.run_path(str(HERE / "joint_fit.py"), run_name="__main__")


def refit(a):
    d = pd.read_parquet(a.counts)
    cat = pd.read_parquet(a.catalogue, columns=["source_id", "cls", "detected", "wide"])
    d = d.merge(cat, on="source_id"); d = d[(d["n_bad"] > 0) & (d["n_bad"] < 0.7 * d["n_win"])]
    d["frac"] = d["n_bad"] / d["n_win"]; d["bin"] = pd.cut(d["g"], GBINS, right=False)
    pick = pd.concat([x for _, b in d.groupby("bin", observed=True)
                      for x in (b[b["detected"]].nlargest(a.n, "frac").assign(sample="worst"),
                                b.sample(min(a.n, len(b)), random_state=1).assign(sample="random"))]).drop_duplicates("source_id", keep="last")
    run(pick, a.root, a.dir, a.j)


def sample(a):
    from astropy.table import Table
    d = pd.read_parquet(a.counts).drop(columns="tile").merge(pd.read_parquet(a.catalogue, columns=["source_id", "tile", "detected", "wide"]), on="source_id")
    d["frac"] = d["n_bad"] / d["n_win"]; d = d[d["detected"]].sort_values("source_id")
    pick = pd.concat([d[(d["frac"] > lo) & (d["frac"] <= hi)].sample(n, random_state=5).assign(sample=f"{100 * lo:.0f}-{100 * hi:.0f}%") for lo, hi, n in TEST_BINS])
    Table.from_pandas(pick[["source_id", "g", "tile", "wide", "n_win", "n_sat", "n_bad", "sample"]], index=False).write(a.out, overwrite=True)
    print(pick.groupby("sample")[["n_bad", "n_sat", "g"]].median())


def test(a):
    from astropy.table import Table
    t = Table.read(a.list)
    pick = pd.DataFrame({c: [x if not np.ma.is_masked(x) else "" for x in t[c]] for c in t.colnames})
    pick["tile"] = pick["tile"].astype(str)
    missing = [r.source_id for r in pick.itertuples() if not image(a.root, r.tile, r.source_id).exists()]
    if missing:
        sys.exit(f"{len(missing)} of {len(pick)} images missing under {a.root}, e.g. {missing[0]}")
    run(pick, a.root, a.dir, a.j, TEST_VARIANTS)


def run(pick, root, outdir, j, variants=VARIANTS):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    pick.drop(columns="bin", errors="ignore").to_parquet(Path(outdir) / "sample.parquet", index=False)
    jobs = [(r.source_id, r.g, getattr(r, "path", None) or image(root, r.tile, r.source_id), f"{outdir}/{v}/{m}",
             v, m == "quad", bool(r.wide)) for r in pick.itertuples() for v in variants for m in ("lin", "quad")]
    print(f"{len(pick)} sources, {len(jobs)} fits")
    with ThreadPoolExecutor(j) as ex:
        list(ex.map(fit_one, jobs))
    report(argparse.Namespace(dir=outdir))


def chosen(d, sid):
    from astropy.table import Table
    p = [Path(d) / m / f"{sid}_joint.ecsv" for m in ("lin", "quad")]
    if not all(x.exists() for x in p):
        return None
    L_, Q_ = (Table.read(x)[0] for x in p)
    r, m = (Q_, "quad") if (L_["chi2"] - Q_["chi2"]) / L_["n_win"] > 0.5 else (L_, "lin")
    return dict(model=m, rho=r["rho"], pa=r["pa"], f=r["f"], x=r["dra*"], y=r["ddec"], ex=r["e_dra*"], ey=r["e_ddec"], d=(r["chi2_single"] - r["chi2"]) / r["n_win"],
                tref=r["tref"], vx=r["mu_ra*"], vy=r["mu_dec"],
                ax=r["acc_ra*"] if m == "quad" else 0., ay=r["acc_dec"] if m == "quad" else 0.,
                red=r["chi2"] / r["dof"], n_win=r["n_win"])


def report(a):
    import qvalue
    from ingest import BOOT_FACTOR, FLOOR, Q_DET, Q_MAP
    variants = [v for v in dict.fromkeys(VARIANTS + TEST_VARIANTS) if (Path(a.dir) / v).is_dir()]
    s = pd.read_parquet(Path(a.dir) / "sample.parquet"); rows = []
    for r in s.itertuples():
        D = {v: chosen(f"{a.dir}/{v}", r.source_id) for v in variants}
        if not all(D.values()):
            print("incomplete:", r.source_id)
            continue
        A = D["all"]; row = dict(source_id=r.source_id, g=r.g, sample=r.sample, f_sat=r.n_sat / r.n_win, f_bad=r.n_bad / r.n_win)
        for v, B in D.items():
            # Removing windows changes the mean epoch. Compare both orientations at the full fit's epoch.
            dt = A["tref"] - B["tref"]
            x = B["x"] + dt * B["vx"] + 0.5 * dt**2 * B["ax"]
            y = B["y"] + dt * B["vy"] + 0.5 * dt**2 * B["ay"]
            same, opp = np.hypot(A["x"] - x, A["y"] - y), np.hypot(A["x"] + x, A["y"] + y)
            row |= {f"{k}_{v}": x for k, x in B.items()} | {f"dpos_{v}": min(same, opp), f"swap_{v}": opp < same}
        rows.append(row)
    o = pd.DataFrame(rows); qm = qvalue.load(Q_MAP)
    for v in variants:
        o[f"q_{v}"] = qvalue.qvalues(qm, o["g"], o[f"rho_{v}"], o[f"f_{v}"], o[f"d_{v}"]); o[f"det_{v}"] = o[f"q_{v}"] < Q_DET
    o.to_csv(Path(a.dir) / "compare.csv", index=False)
    err = np.hypot(np.hypot(BOOT_FACTOR * o["ex_all"], FLOOR), np.hypot(BOOT_FACTOR * o["ey_all"], FLOOR))   # catalogue recipe, both axes
    o["bin"] = o["sample"] if o["sample"].astype(str).str.contains("%").any() else o["sample"].astype(str) + " G " + pd.cut(o["g"], GBINS, right=False).astype(str)
    for v in variants[1:]:
        o["dp"], o["sig"] = o[f"dpos_{v}"], o[f"dpos_{v}"] / err
        o["both"] = o["det_all"] & o[f"det_{v}"]
        b, p = o.groupby("bin"), o[o["both"]].groupby("bin")
        print(f"\n{v} against all windows (positions: detected in both)")
        print(pd.DataFrame({"n": b.size(), "red_all": b["red_all"].median().round(2), "red_new": b[f"red_{v}"].median().round(2), "det_all": b["det_all"].sum(),
                            "lost": b.apply(lambda x: int((x.det_all & ~x[f"det_{v}"]).sum())), "gained": b.apply(lambda x: int((~x.det_all & x[f"det_{v}"]).sum())),
                            "dpos_med": p["dp"].median().round(2), "dpos_p90": p["dp"].quantile(.9).round(2), "gt3mas": p["dp"].agg(lambda q: int((q > 3).sum())),
                            "gt1sigma": p["sig"].agg(lambda q: int((q > 1).sum())), "gt3sigma": p["sig"].agg(lambda q: int((q > 3).sum())),
                            "swapped": p[f"swap_{v}"].sum()}).to_string())


if __name__ == "__main__":
    if sys.argv[1:2] == ["_fit"]:
        sys.exit(_fit(sys.argv[2:]))
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("count"); p.add_argument("list"); p.add_argument("root"); p.add_argument("out"); p.add_argument("-j", type=int, default=8)
    p = sub.add_parser("refit"); p.add_argument("counts"); p.add_argument("catalogue"); p.add_argument("root"); p.add_argument("dir")
    p.add_argument("-n", type=int, default=25); p.add_argument("-j", type=int, default=8)
    p = sub.add_parser("sample"); p.add_argument("counts"); p.add_argument("catalogue"); p.add_argument("out")
    p = sub.add_parser("test"); p.add_argument("list"); p.add_argument("root"); p.add_argument("dir"); p.add_argument("-j", type=int, default=8)
    p = sub.add_parser("report"); p.add_argument("dir")
    a = ap.parse_args()
    {"count": count, "refit": refit, "sample": sample, "test": test, "report": report}[a.cmd](a)
