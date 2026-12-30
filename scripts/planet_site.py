"""The DR4 planet candidates on the website: html/planets.html and the star pages (html/js/planet.js).

    uv run scripts/planet_site.py table [--site html] [--code-version REV]     # -> html/data/planets/, html/download/planet_*.csv
    uv run scripts/planet_site.py maps [-j 3] [--site html] [--ids 1,2] [--limit N]   # -> html/plots_planets/<sid>.rmap, resumable, ~2 s per star

`table` needs data/planet_candidates (planet_candidates.py, candidate_orbits.py, candidate_companions.py) and selections/spectroscopy.ecsv: table.json has the columns of the overview page,
<n>.json all columns of the stars with (source_id >> 35) % 64 = n, meta.json the counts and the download sizes. Independent of build_site.py, which leaves these folders alone.
`maps` needs the epoch images (data/faint/candidates, data/bright/images). It repeats the orbit test and stops if the gain differs from the published table. Files as in site_plots.py, plus header["test"]:
separation along scan of every transit from the image shape against that on the DR4 orbit, and the gains of the 18 turned and shifted copies.
"""
import argparse
import datetime
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/planet_candidates"
GAIN, LEAST, BUCKETS = 0.25, 16.0, 64
VERDICTS = [("pair", "luminous companion"), ("pair_orbit", "luminous companion, DR4 orbit doubtful"), ("signal", "unclear signal"), ("none", "no light from a companion"), ("close", "too close to tell")]


def tab(p):
    return Table.read(p).to_pandas()


def candidates():
    """The published table with verdict and spectroscopy, by source_id."""
    c = tab(D / "candidates.ecsv").set_index("source_id"); k = tab(D / "companions.ecsv"); k = k[k.set == "missed"].set_index("source_id")
    one = c.index.isin(k.index[k.one_orbit.astype(bool)])  # counted as pairs in the paper
    c["verdict"] = np.select([c.luminous, one, c.gain > GAIN, c.expected > LEAST], ["pair", "pair_orbit", "signal", "none"], "close")
    c["third"] = c.index.isin(k.index[~k.one_orbit.astype(bool)])
    s = tab(ROOT / "selections/spectroscopy.ecsv").drop_duplicates("source_id").set_index("source_id")
    for n in ("verdict", "reference", "note"):
        c[f"spec_{n}" if n != "verdict" else "spec"] = s[n].reindex(c.index)
    c["abs_g"] = c.g + 5 * np.log10(c.parallax.where(c.parallax > 0)) - 10; c["period_yr"] = c.period / 365.25
    return c


def clean(v):
    if v is None or v is pd.NA or isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return float(f"{v:.6g}") if isinstance(v, (float, np.floating)) else v if isinstance(v, str) else int(v)


def table(site, rev):
    out, dl = site / "data/planets", site / "download"; out.mkdir(parents=True, exist_ok=True); dl.mkdir(parents=True, exist_ok=True); c = candidates()
    dump = lambda name, x: (out / name).write_text(json.dumps(x, separators=(",", ":"), ensure_ascii=False))
    o = tab(D / "orbits.ecsv").set_index("source_id").drop(columns=["gaia_candidate_id", "g", "bp_rp", "luminous", "wd_candidate", "gain", "dr4_P_yr", "dr4_e", "parallax", "e_parallax"]); o = o.rename(columns=dict(size="orbit_size"))
    full = c.join(o[[k for k in o if not k.startswith("free_")]])
    coord = {s: (round(float(a), 6), round(float(d), 6)) for s, a, d in zip(c.index, c.ra, c.dec)}
    rows = {s: {k: clean(v) for k, v in r.items()} | dict(source_id=str(s), ra=coord[s][0], dec=coord[s][1]) for s, r in full.to_dict("index").items()}
    for b in range(BUCKETS):
        dump(f"{b}.json", {str(s): {k: v for k, v in r.items() if v is not None} for s, r in rows.items() if (s >> 35) % BUCKETS == b})
    cols = ["source_id", "gaia_candidate_id", "origin", "verdict", "g", "bp_rp", "abs_g", "parallax", "period_yr", "eccentricity", "expected", "gain", "size", "rank", "spec", "orbit", "good", "mass", "wd_candidate"]
    dump("table.json", {k: [r.get(k) for r in rows.values()] for k in cols})
    csv = c.reset_index().drop(columns=["abs_g", "period_yr", "third"]); csv.to_csv(dl / "planet_candidates.csv", index=False)
    v = c.verdict; tab(D / "orbits.ecsv").to_csv(dl / "planet_candidate_orbits.csv", index=False)
    meta = dict(built=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC"), code_version=rev, n=len(c), buckets=BUCKETS, rules=dict(gain=GAIN, least=LEAST, rank=3, factor=1.5),
                verdicts=[dict(id=k, label=l, n=int((v == k).sum())) for k, l in VERDICTS], orbits={k: int(n) for k, n in o.orbit.value_counts().items()},
                downloads={f: (dl / f).stat().st_size for f in ("planet_candidates.csv", "planet_candidate_orbits.csv")})
    dump("meta.json", meta); print(json.dumps(meta, indent=1)); print("table.json", (out / "table.json").stat().st_size, "bytes; largest bucket", max((out / f"{b}.json").stat().st_size for b in range(BUCKETS)))


class Recorder:
    """An LSF that remembers the windows of its last call: those that Star keeps."""

    def __init__(self, lib):
        self.lib, self.x, self.windows = lib, lib.x, None

    def profiles(self, o):
        self.windows = o; return self.lib.profiles(o)


def relative_orbit(sid, row):
    """Projected separation per window and flux ratio of the relative orbit in orbits.ecsv; None without one."""
    import candidate_orbits as C
    if row.orbit in ("dr4", "faint"):
        k, name, w = "prior_x", "flagged", C.by_elements
    elif row.orbit == "images":
        k, w = "free_x", C.by_thiele_innes; name = "discrepant" if row.luminous else "missed"
    else:
        return None
    d = json.loads((D / f"orbits_{name}/{sid}.json").read_text()); x = np.array(d[k]); return (lambda s: w(x, s)), x[-1] / (1 - x[-1])


def one(job):
    sid, r, orbs, rel, dst = job; os.nice(10)
    from scipy.optimize import minimize
    import bright_candidates as B
    import candidate_orbits as C
    import fit_1d as F
    import lsf_1d as M
    from faint_orbit_test import gains, sky_max
    from pair_residuals import EDGES
    from site_plots import encode, pack
    faint = r["g"] > 13; path = ROOT / ("data/faint/candidates" if faint else "data/bright/images") / f"{sid}.parquet"
    if not path.exists():
        return sid, "no images"
    lib = Recorder(M.LSF1D() if faint else B.LSF2D(r["g"])); s = F.Star(F.read(path, r["g"], r["bp_rp"]) if faint else B.windows(path, r["g"], r["bp_rp"]), lib); o = lib.windows
    for k, orb in enumerate(orbs):
        q, size = gains(s, orb); rank = float((q[1:, 0] >= q[0, 0]).mean())
        if abs(q[0, 0] - r["gain"]) <= 1e-3 * max(1, r["gain"]) and abs(rank - r["rank"]) <= 0.01:
            break
    else:
        return sid, f"gain {q[0, 0]:.4f}, rank {rank:.2f}; published {r['gain']:.4f}, {r['rank']:.2f}"
    if k:
        print(f"{sid}: tested with the other DR4 solution, P {orb['period']:.1f} d instead of {orbs[0]['period']:.1f}", flush=True)

    P, e, tp = orb["period"] / 365.25, min(orb["eccentricity"], 0.95), orb["t_periastron"] / 365.25; ti = [orb[k] / size for k in ("tia", "tib", "tif", "tig")]
    unit = lambda each: C.track(P, e, tp, ti, *((s.wS, s.wC, s.wt) if each else (s.S, s.C, s.t))); u = unit(False)
    cost = lambda p: s.chi2(p[0] * u, np.clip(p[1], 0.02, 1)).sum() + 1e6 * max(p[1] - 1, 0.02 - p[1], 0)
    fit = min((minimize(cost, (sign * q[0, 1], min(q[0, 2], 0.95)), method="Nelder-Mead") for sign in (1, -1)), key=lambda z: z.fun).x; models = {"dr4": (fit[0] * unit(True), float(np.clip(fit[1], 0.02, 1)))}
    if rel is not None:
        z = relative_orbit(sid, rel); models |= {"orbit": (z[0](s), z[1])} if z else {}
    if faint:
        saved = json.loads((ROOT / f"data/faint/candidate_fits/{sid}.json").read_text())["quad"]; p = [saved[k] for k in ("dra", "ddec", "mu_ra", "mu_dec", "acc_ra", "acc_dec")]; models["quad"] = (s.w("quad", p, True), saved["f"])
    elif json.loads((ROOT / f"data/bright/candidates/{sid}.json").read_text()).get("free_gain", 0) > 0.1:
        _, p, _ = F.fit(s, ("linear", "quad"))["quad"]; models["quad"] = (s.w("quad", p[:-1], True), float(F.ratio(p[-1])))

    X = np.where(s.X > 9e4, np.nan, s.X); x0, flux = M.single(s.L, lib.x, X, np.where(s.V > 0, s.P, np.nan), s.V)[:2]; flux = np.where(flux > 0, flux, np.nan)[:, None]; nb, nw = len(EDGES) - 1, s.nwin
    b = np.digitize(np.nan_to_num(X - x0[:, None], nan=1e6), EDGES) - 1; ok = (b >= 0) & (b < nb) & (s.V > 0); cell = (np.arange(nw)[:, None] * nb + b)[ok]; n = np.bincount(cell, minlength=nw * nb)

    def picture(w, f):
        c, res = s.windows(w, f)[:2]; res = (-res / np.sqrt(np.where(s.V > 0, s.V, 1)) / flux)[ok]
        return c, np.where(n > 0, np.bincount(cell, res, nw * nb) / np.maximum(n, 1), np.nan).reshape(nw, nb)
    single, maps = picture(np.zeros(nw), 0.0); info = []; pics = {"single": maps}
    for k, (w, f) in models.items():
        c, pics[k] = picture(w, f); info.append(dict(name=k, chi2=float(c), chi2_single=float(single), f=float(min(f, 1 / f))))
    vmax = float(np.nanpercentile(np.abs(maps), 98)); mid = (EDGES[1:] + EDGES[:-1]) / 2; code = (vmax / 8, 4 * vmax)

    # with a signal the scale of the fit, otherwise what two similar stars would show
    seen = r["gain"] > GAIN; K, f = (abs(fit[0]), models["dr4"][1]) if seen else (r["expected"], 1.0); T = s.T[:, :, int(np.abs(F.FG - f).argmin())]; T = np.minimum(T, T[:, ::-1])[:, F.NW:]; m = F.WG[F.NW:]; near = T <= T.min(1, keepdims=True) + C.inflate(r["g"]) ** 2
    num = lambda a, d=1: np.round(np.asarray(a, float), d).tolist()
    test = dict(year=num(s.t + F.TREF, 3), sep=num(m[T.argmin(1)]), lo=num(m[near.argmax(1)]), hi=num(m[len(m) - 1 - near[:, ::-1].argmax(1)]), pred=num(np.abs(K * u)), scale=float(K), f=float(f), seen=bool(seen),
                gain=float(q[0, 0]), turned=num(q[1:12, 0], 4), shifted=num(q[12:, 0], 4))
    chosen = "orbit" if "orbit" in models else "quad" if "quad" in models and not r["luminous"] and seen else "dr4"
    header = dict(version=1, nw=nw, x0=float(mid[0]), dx=float(mid[1] - mid[0]), vmax=vmax, code=code, chosen=chosen, models=info, test=test)
    arr = dict(year=o["year"].astype("<f8"), theta=o["th"].astype("<f4"), tid=o["tid"].astype("<i8"), **{k: o[k].astype("u1") for k in ("fov", "row", "strip")}, gate=np.asarray(o["gate"] if "gate" in o else np.zeros(nw)).astype("i1"))
    data = pack(header, arr | {f"map_{k}": encode(p, *code) for k, p in pics.items()}); part = dst.with_suffix(".part"); part.write_bytes(data); part.replace(dst); return sid, len(data)


def other_orbits():
    """Further DR4 solutions by source_id: part of the G > 13 stars were tested with one that is not the most significant."""
    from candidate_orbits import DR4, thiele_innes
    a = tab(DR4); a = a[a.source_id.duplicated(keep=False) & a.semi_major_axis.notna()]; o = {}
    for x in a.itertuples():
        ti = thiele_innes(x.semi_major_axis, *np.radians([x.arg_periastron, x.pos_ascending_node, x.inclination]))
        o.setdefault(x.source_id, []).append(dict(period=x.period, eccentricity=x.eccentricity, t_periastron=x.t_periastron) | dict(zip(("tia", "tib", "tif", "tig"), ti)))
    return o


def maps(site, j, ids, limit):
    out = site / "plots_planets"; out.mkdir(parents=True, exist_ok=True); c = candidates(); orb = tab(ROOT / "data/faint/orbits.ecsv").set_index("source_id"); rel = tab(D / "orbits.ecsv").set_index("source_id"); more = other_orbits()
    c = c.iloc[np.argsort(c.verdict.map({k: i for i, (k, _) in enumerate(VERDICTS)}), kind="stable")]  # the pairs first
    jobs = [(int(s), r, [orb.loc[s].to_dict(), *more.get(s, [])], rel.loc[s] if s in rel.index else None, out / f"{s}.rmap") for s, r in c[["g", "bp_rp", "gain", "rank", "expected", "luminous"]].to_dict("index").items() if not ids or s in ids]
    jobs = [x for x in jobs if ids or not x[-1].exists()][:limit or None]; t0, size, bad = time.time(), [], []; print(len(jobs), "to do", flush=True)
    with Pool(j, maxtasksperchild=200) as p:
        for k, (sid, r) in enumerate(p.imap_unordered(guarded, jobs), 1):
            size.append(r) if isinstance(r, int) else (bad.append(sid), print("FAILED", sid, r, flush=True))
            if k % 200 == 0:
                print(f"{k} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    print(f"{len(size)} maps, {np.mean(size or [0]) / 1e3:.0f} kB per star, {len(bad)} failed, {time.time() - t0:.0f} s")


def guarded(job):
    try:
        return one(job)
    except Exception as e:  # noqa: BLE001
        return job[0], f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["table", "maps"]); ap.add_argument("--site", type=Path, default=ROOT / "html"); ap.add_argument("--code-version", default="unknown")
    ap.add_argument("-j", type=int, default=3); ap.add_argument("--ids", default=""); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    table(a.site, a.code_version) if a.what == "table" else maps(a.site, a.j, {int(s) for s in a.ids.split(",") if s}, a.limit)
