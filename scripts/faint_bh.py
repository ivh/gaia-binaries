"""The black-hole candidates of gaiadr4.bh_two_body_orbit (126 stars) in the epoch images: third stars at 40-250 mas, and light from the dark component where the orbit is wide enough.

    uv run scripts/faint_bh.py list             # -> data/faint/bh/candidates.ecsv
    uv run scripts/faint_bh.py images           # DZA mirror, one process; set DZA_MAX_MBPS
    uv run scripts/faint_bh.py fit [-j 3]       # G > 13: fit_1d.py -> data/faint/bh/fits/; G < 13: joint_fit.py --wide -> data/faint/bh/{lin,quad}/
    uv run scripts/faint_bh.py report           # -> data/faint/bh/report.ecsv

size: largest projected separation from the masses, period, parallax and orientation. For G > 13 and size > 8 mas the orbit is tested as in faint_orbit_test.py, and f_max is the limiting flux ratio of a companion
on that orbit with that size that raises chi2 by less than 9 times the scatter of the fit (chi2/dof, at least 1).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/faint/bh"; LIST, IMG = OUT / "candidates.ecsv", OUT / "images"


def candidates():
    from faint_candidates import query
    t = query("""SELECT b.source_id, b.gaia_black_hole_name AS name, b.confidence_level, b.refute_reason, b.solution_type, b.period, b.eccentricity, b.t_periastron, b.semi_major_axis AS a_phot, b.inclination AS inc, b.arg_periastron AS om,
        b.pos_ascending_node AS node, b.m1, b.m2, b.m2_lower, b.m2_upper, b.fluxratio_upper, b.parallax, g.phot_g_mean_mag AS g, g.bp_rp, g.b, a.ruwe, a.ipd_gof_harmonic_amplitude AS hamp, a.ipd_frac_multi_peak AS mp
        FROM gaiadr4.bh_two_body_orbit AS b JOIN gaiadr4.gaia_source AS g ON g.source_id = b.source_id JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = b.source_id""")
    t["size"] = sizes(t)
    t.sort("source_id"); OUT.mkdir(parents=True, exist_ok=True); t.write(LIST, overwrite=True); print(len(t), "candidates,", (t["g"] > 13).sum(), "with G > 13")


def sizes(t):
    from faint_orbit_test import projected_size
    f = lambda c: np.ma.filled(t[c].astype(float), np.nan)
    m2 = np.where(np.isfinite(f("m2")), f("m2"), (f("m2_lower") + f("m2_upper")) / 2)
    m = np.where(np.isfinite(m2), m2, 5) + np.where(np.isfinite(f("m1")), f("m1"), 1)
    axis = f("parallax") * (m * (f("period") / 365.25) ** 2) ** (1 / 3)
    # Rotation by the longitude of the node leaves the projected distance unchanged.
    ci, w = np.cos(np.radians(f("inc"))), np.radians(f("om"))
    return projected_size(axis, f("eccentricity"), np.cos(w), np.sin(w) * ci, -np.sin(w), np.cos(w) * ci)


def images():
    import dza
    IMG.mkdir(exist_ok=True)
    for s in Table.read(LIST)["source_id"].tolist():
        if not (IMG / f"{s}.parquet").exists():
            try:
                dza.fetch("EpochImage", [s], str(IMG))
            except Exception as e:  # noqa: BLE001
                print("FAILED", s, repr(e)[:150], flush=True)
    print(len(list(IMG.glob("*.parquet"))), "images")


def faint(r):
    import fit_1d as F
    import lsf_1d as M
    import pyarrow.parquet as pq
    from faint_orbit_test import gains
    os.nice(10); s, fn = r["id"], OUT / "fits" / f"{r['id']}.json"
    sig = F.signature()
    test_orbit = r["size"] > 8 and np.isfinite(r["tia"])
    if fn.exists():
        old = json.loads(fn.read_text())
        if old.get("sig") == sig and ("orbit" in old) == test_orbit:
            if not test_orbit or np.isclose(old.get("projected_mas", np.nan), r["size"]):
                return
    lib = M.LSF1D(); o = M.rows_to_windows(pq.read_table(IMG / f"{s}.parquet").to_pylist(), {s: r["g"]}, {s: r["c"]}); d = dict(id=s, sig=sig, nwin=len(o["src"]))
    if len(o["src"]) >= 80:
        st = F.Star(o, lib); d |= {m: {k: v if isinstance(v, str) else float(v) for k, v in F.row(st, m, x).items()} for m, x in F.fit(st, ("linear", "quad")).items()}
        if test_orbit:
            q, amp = gains(st, r); d["orbit"] = dict(gain=q[0, 0], size=q[0, 1], f=q[0, 2], rank=float((q[1:, 0] >= q[0, 0]).mean()))
            x, y = F.kepler(r["period"] / 365.25, min(r["eccentricity"], 0.95), r["t_periastron"] / 365.25, st.wt); w = r["size"] / amp * ((r["tib"] * x + r["tig"] * y) * st.wS + (r["tia"] * x + r["tif"] * y) * st.wC)
            from scipy.optimize import brentq
            chi = lambda v: min(st.windows(k * w, v)[0] for k in (1, -1))
            f = np.r_[0., 0.001, np.geomspace(0.005, 1, 40)]
            c = np.array([chi(v) for v in f])
            limit = c.min() + 9 * max(1, st.single / st.dof)
            i = np.flatnonzero(c <= limit)[-1]
            d["f_max"] = brentq(lambda v: chi(v) - limit, f[i], f[i+1]) if i < len(f)-1 else 1.
            d["f_best"], d["projected_mas"] = float(f[c.argmin()]), r["size"]
    fn.write_text(json.dumps(d))


def fit(j):
    import fit_jobs
    import lsf
    t = Table.read(LIST); t["size"] = sizes(t)
    num = lambda r, k: float(np.ma.filled(np.ma.asarray(r[k], float), np.nan)); jobs, bright = [], []
    for r in t:
        s = int(r["source_id"])
        if not (IMG / f"{s}.parquet").exists():
            continue
        if num(r, "g") < 13:
            due = {m: OUT / m for m in ("lin", "quad") if not (OUT / m / f"{s}_joint.ecsv").exists()}
            if due:
                bright.append((IMG / f"{s}.parquet", ROOT / "data/epoch_image" / ("templates_all" if num(r, "g") < 11 else "templates_faint_all"), due, ["--noplot", "--wide"], s))
            continue
        a, i, w, O = num(r, "a_phot"), *(np.radians(num(r, k)) for k in ("inc", "om", "node")); C, S, ci = np.cos, np.sin, np.cos(i)
        jobs.append(dict(id=s, g=num(r, "g"), c=num(r, "bp_rp"), **{k: num(r, k) for k in ("period", "eccentricity", "t_periastron", "size")}, tia=a * (C(w) * C(O) - S(w) * S(O) * ci), tib=a * (C(w) * S(O) + S(w) * C(O) * ci), tif=a * (-S(w) * C(O) - C(w) * S(O) * ci), tig=a * (-S(w) * S(O) + C(w) * C(O) * ci)))
    for d in ("fits", "lin", "quad"):
        (OUT / d).mkdir(exist_ok=True)
    with Pool(j) as p:
        p.map(faint, jobs, chunksize=1)
    print(len(jobs), "faint stars processed", flush=True)
    if not bright:
        return
    cache = fit_jobs.colours() | {int(r["source_id"]): float(r["bp_rp"]) for r in t}
    for d in ("lin", "quad"):
        mark = OUT / d / "LSF"
        if mark.exists() and mark.read_text().strip() != lsf.lsf_version():
            raise ValueError(f"{mark}: existing bright fits use another LSF")
        mark.write_text(lsf.lsf_version() + "\n")
    with ThreadPoolExecutor(j) as ex:
        bad = [str(x[0].stem) for x, code in zip(bright, ex.map(lambda x: fit_jobs.run(*x, cache), bright)) if code]
    print(len(bright), "bright stars fitted, failed:", bad)


def report():
    from faint_split import chosen, nulls, threshold
    from null_companions import read_fits
    t = Table.read(LIST); t["size"] = sizes(t)
    o, n = [], nulls(); b = read_fits(OUT, t["source_id"].tolist())
    for r in t:
        s, g = int(r["source_id"]), float(r["g"]); d = dict(source_id=s, name=("" if r["name"] is np.ma.masked else str(r["name"])), g=g, bp_rp=float(r["bp_rp"]), size=float(r["size"]), confidence=int(r["confidence_level"]), refuted=("" if r["refute_reason"] is np.ma.masked else str(r["refute_reason"]))); f = OUT / "fits" / f"{s}.json"
        if g > 13 and f.exists() and "linear" in (j := json.loads(f.read_text())):
            if "orbit" in j and not np.isclose(j.get("projected_mas", np.nan), r["size"]):
                raise ValueError(f"{s}: rerun faint_bh.py fit with the projected orbit")
            m = chosen(j); d |= {k: m[k] for k in ("gain", "rho", "pa", "f")} | dict(rchi2=m["chi2"] / m["dof"], thr=float(threshold(n, g, float(r["bp_rp"]), m["rho"], m["f"])), f_max=j.get("f_max", np.nan), **{f"orbit_{k}": v for k, v in j.get("orbit", {}).items()})
        elif s in b.index:
            d |= dict(gain=b.gain[s], rho=b.rho[s], f=b.f[s])
        o.append(d)
    c = list(dict.fromkeys(k for x in o for k in x)); t = Table({k: [x.get(k, "" if k in ("name", "refuted") else np.nan) for x in o] for k in c}); t.write(OUT / "report.ecsv", overwrite=True); p = t.to_pandas()
    print(len(p), "stars,", p.gain.notna().sum(), "fitted"); q = p[(p.gain > np.where(p.thr.notna(), p.thr, 1)) & p.rho.between(40, 250)]; print("\ncompanions at 40-250 mas (G > 13: above the threshold of the nulls; G < 13: gain > 1, no q-value)"); print(q.sort_values("gain", ascending=False).round(2).to_string(index=False)); print("\nwide orbits"); print(p[p["size"] > 8].sort_values("size", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["list", "images", "fit", "report"]); ap.add_argument("-j", type=int, default=3); a = ap.parse_args()
    {"list": candidates, "images": images, "fit": lambda: fit(a.j), "report": report}[a.what]()
