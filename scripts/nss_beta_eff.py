"""Centroid response beta_eff for the NSS-orbit test pairs (scripts/nss_orbit_run.py): the fitted centroid of a partly
resolved blend follows the companion less than the light centroid beta = f/(1+f) does, so B = beta_eff - k, not
beta - k (Sect. sec:res_masses; the pilot's version is photocentre.py --beta-eff).

    DZA_MAX_MBPS=1.6 uv run scripts/nss_beta_eff.py [ROOT] --fetch-factors
    GAIA_OFFLINE=1 uv run scripts/nss_beta_eff.py [ROOT] [-j 3]
    uv run scripts/nss_beta_eff.py [ROOT] --measure ASTROMETRY [-j 3]

The first command prepares the missing EpochImage columns for reduced images.
It can run before the orbit refits. The second command uses local files only.

For every individual NSS fit: companion on s x (NSS photocentre orbit) at each
window's epoch, blend = (L(x) + f L(x - w)) / (1 + f) with the window's LSF, single-star LSF fit -> centroid shift c;
fit c against w alongside position, proper motion and parallax. This approximates a fixed-shape
orbit fit with equal CCD weights. Keep the unadjusted slope as beta_raw in beta_eff.ecsv.

The DR4 positions show only a part (PART) of this shift beyond the centre of light. --measure finds it from the epoch
astrometry (DataLink csv, one <source_id>.csv per star): only the part that is not proportional to w can be told
from the unknown mass ratio, so the slope of the observed on the predicted curvature is taken for the whole shift.
The orbit of the images alone is not exact. What the slope would be if the orbit of DR4 (fixed shape) were the true one is known
for a part of 0 and of 1, and the measured slope is corrected for it.
"""
import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.table import Table, vstack
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from centroid_response import centroid, orbit_response  # noqa: E402
from paths import FITS, NSS_ORBITS  # noqa: E402
from site_plots import LIBRARIES  # noqa: E402

D = Path(NSS_ORBITS)
FACTORS = Path("data/epoch_image/nss_orbit_test/parallax")  # independent of the LSF
PART = 0.3  # +- 0.03, --measure on 130 pairs with G < 13 (2026-12-29); 0.4 for f < 0.3 and 0.2 for f > 0.5. 48 +- 8 % for the red planet candidates (candidate_companions.py)
FACTOR_COLUMNS = ["source_id", "transit_id", "parallax_factor_al"]
T0REF = 2017.5  # NSS t_periastron counts from J2017.5 (nss_orbit_fit.py)


def factor_map(path, sid, tids):
    rows = pq.read_table(path, columns=FACTOR_COLUMNS).to_pylist()
    factors = {}
    for row in rows:
        tid, pf = row["transit_id"], row["parallax_factor_al"]
        if row["source_id"] != sid or tid in factors:
            raise ValueError(f"{path}: wrong source or duplicate transit {tid}")
        factors[tid] = pf
    missing = {t for t in tids if factors.get(t) is None or not np.isfinite(factors[t])}
    if missing:
        raise ValueError(f"{path}: missing AL parallax factors for {len(missing)} used transits")
    return factors


def prepare_factors(images):
    cache = FACTORS
    cache.mkdir(parents=True, exist_ok=True)
    needed = {}
    for sid, img in images.items():
        inline = "parallax_factor_al" in pq.read_schema(img).names
        path = img if inline else cache / img.name
        tids = {w["tid"] for w in L.read_windows(str(img))}
        if path.exists():
            factor_map(path, sid, tids)
        else:
            needed[sid] = tids
    print(f"{len(images)} sources, {len(needed)} require a download", flush=True)
    if not needed:
        return
    if os.environ.get("GAIA_OFFLINE") == "1":
        raise SystemExit("Unset GAIA_OFFLINE to fetch missing factors.")
    import dza
    # dza.fetch writes only after the whole request succeeds. Checkpoint small batches.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        ids = sorted(needed)
        for i in range(0, len(ids), 10):
            batch = ids[i:i + 10]
            dza.fetch("EpochImage", batch, tmp, columns=FACTOR_COLUMNS)
            for sid in batch:
                path = Path(tmp) / f"{sid}.parquet"
                factor_map(path, sid, needed[sid])
                path.replace(cache / path.name)
            print(f"Verified {i + len(batch)}/{len(ids)} downloads", flush=True)


def nss_table():
    o = pd.read_parquet("data/xmatch/nss_orbit.parquet")
    o = o[o.solution_type.isin(["Orbital", "AstroSpectroSB1", "OrbitalAlternative"])]
    return o.sort_values("significance", ascending=False).drop_duplicates("source_id").set_index("source_id")


def thiele_innes(o):
    TI = np.array([o.a_thiele_innes, o.b_thiele_innes, o.f_thiele_innes, o.g_thiele_innes], float)
    if not np.all(np.isfinite(TI)):  # 'Orbital' solutions: Campbell elements only
        w_, O_, i_ = np.radians([o.arg_periastron, o.pos_ascending_node, o.inclination]); a0 = float(o.semi_major_axis)
        TI = a0 * np.array([np.cos(w_) * np.cos(O_) - np.sin(w_) * np.sin(O_) * np.cos(i_),
                            np.cos(w_) * np.sin(O_) + np.sin(w_) * np.cos(O_) * np.cos(i_),
                            -np.sin(w_) * np.cos(O_) - np.cos(w_) * np.sin(O_) * np.cos(i_),
                            -np.sin(w_) * np.sin(O_) + np.cos(w_) * np.cos(O_) * np.cos(i_)])
    return TI


def track(P, e, T0, ti, t):
    M = 2 * np.pi * (t - T0) / P
    E = M.copy()
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    X, Y = np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)
    A, B, F, G = ti
    return B * X + G * Y, A * X + F * Y   # dra*, ddec


def one(args):
    sid, img, g, s, f, P, e, T0, ti = args
    lsfs = L.cached_lsfs(next(lib for gmax, lib in LIBRARIES if g < gmax))
    windows = L.read_windows(str(img), g=g)
    path = img if "parallax_factor_al" in pq.read_schema(img).names else FACTORS / img.name
    if not path.exists():
        raise FileNotFoundError(f"{path}: run nss_beta_eff.py --fetch-factors first")
    factors = factor_map(path, sid, {w["tid"] for w in windows})
    years = np.array([w["year"] for w in windows])
    theta = np.radians([w["theta"] for w in windows])
    pf = np.array([factors[w["tid"]] for w in windows], float)
    dra, dde = track(P, e, T0, s * ti, years)
    sep = dra * np.sin(theta) + dde * np.cos(theta)
    shifts = np.array([centroid(L.get_lsf(lsfs, w), w["x"], v, f) for w, v in zip(windows, sep, strict=True)])
    adjusted = orbit_response(theta, years - T0REF, pf, sep, shifts)
    beta = f / (1 + f)
    return sid, beta, beta + PART * (adjusted - beta), (sep @ shifts) / (sep @ sep), s


def epoch_astrometry(path):
    """AF observations used by AGIS: time from T0REF [yr], position and error [mas], scan angle, parallax factor."""
    d, out = pd.read_csv(path), []
    cell = lambda x: [np.nan if v.strip() in ("", "null", "NULL", "NaN", "nan") else {"true": 1.0, "false": 0.0}.get(v.strip().lower(), v) for v in str(x).strip('"()').split(",")]
    for r in d.itertuples():
        t, x, e, a, use = (np.array(cell(getattr(r, k))[1:], float) for k in ("obs_time_tcb", "centroid_pos_al", "centroid_pos_error_al", "scan_pos_angle", "used_by_agis_al"))
        ok = (use == 1) & np.isfinite(t * x * e * a * r.parallax_factor_al) & (np.abs(x) < 2000)
        out.append(np.c_[2010 + t * 1e-9 / 86400 / 365.25 - T0REF, x, np.hypot(e, 0.05), np.radians(a), np.full(len(t), r.parallax_factor_al)][ok])
    return np.concatenate(out).T


def measure(args):
    """part of the predicted shift beyond the centre of light seen in the DR4 positions, and its error; the orbit is that of the images alone"""
    sid, img, g, r, path, ti = args
    lsfs = L.cached_lsfs(next(lib for gmax, lib in LIBRARIES if g < gmax))
    windows = L.read_windows(str(img), g=g)
    t, y, e, theta, pf = epoch_astrometry(path)
    S, C, f = np.sin(theta), np.cos(theta), r["f_free"]
    dra, dde = track(r["P_free"], r["e_free"], r["T0_free"], [r[f"{k}_free"] for k in "ABFG"], t + T0REF)
    w = dra * S + dde * C
    x0, y0 = track(r["P_nss"], r["e_nss"], r["T0_nss"], r["s"] * ti, t + T0REF)
    w0, f0 = x0 * S + y0 * C, r["f"]
    some = windows[::max(len(windows) // 24, 1)]

    def further(v, f):
        grid = np.linspace(-1.02, 1.02, 21) * np.abs(v).max()
        return CubicSpline(grid, np.mean([[centroid(L.get_lsf(lsfs, x), x["x"], u, f) - f / (1 + f) * u for u in grid] for x in some], axis=0))(v)

    cols = [S, C, pf, S * t, C * t, w, S * t**2, C * t**2, S * t**3, C * t**3]
    A = np.column_stack(cols) / e[:, None]
    rest = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    z, q = rest(further(w, f) / e), rest(y / e)
    slope = lambda v: z @ rest(v / e) / (z @ z)
    none, full = slope(r["k"] * w0), slope(further(w0, f0))
    return sid, (slope(y) - none) / full, np.sqrt(q @ q / len(q) / (z @ z)) / full, slope(y), f0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root", nargs="?", default=FITS); ap.add_argument("-j", type=int, default=3)
    ap.add_argument("--fetch-factors", action="store_true", help="prepare and verify AL parallax factors only")
    ap.add_argument("--measure", metavar="ASTROMETRY", type=Path, help="folder with the epoch astrometry")
    a = ap.parse_args()
    L.match_fits(f"{a.root}/fits")
    files = sorted(D.glob("[0-9]*.ecsv"))
    if not files:
        ap.error(f"no individual orbit fits in {D}")
    cat = Table.read("selections/nss_orbits.ecsv").to_pandas().set_index("source_id")
    images = {sid: Path(f"{a.root}/images") / str(cat.at[sid, "tile"]) / f"{sid}.parquet"
              for sid in (int(p.stem) for p in files)}
    if a.fetch_factors:
        prepare_factors(images)
        return
    summ = vstack([Table.read(p) for p in files]).to_pandas()
    if a.measure:
        s = summ[(summ.s < 0) & (summ.ti_corr.abs() > 0.9) & (np.abs(summ.P_free / summ.P_nss - 1) < 0.1) & (summ.chi2_fixed < summ.chi2_quad)]  # as nss_orbit_summary.py
        o = nss_table()
        jobs = [(k, images[k], float(cat.g[k]), r, a.measure / f"{k}.csv", thiele_innes(o.loc[k])) for r in s.to_dict("records") for k in [int(r["source_id"])]]
        with ProcessPoolExecutor(a.j) as ex:
            m = Table(rows=list(ex.map(measure, [j for j in jobs if j[4].exists()])), names=["source_id", "part", "e_part", "slope", "f"])
        m.write(D / "centroid_part.ecsv", overwrite=True)
        rng = np.random.default_rng(1)
        for lab, k in (("all", m["f"] > 0), ("f < 0.3", m["f"] < 0.3), ("f 0.3-0.5", (m["f"] >= 0.3) & (m["f"] < 0.5)), ("f > 0.5", m["f"] >= 0.5)):
            v = np.asarray(m["part"][k])
            print(f"{lab:9s} {len(v):3d} pairs: part {np.median(v):.2f} +- {np.std([np.median(rng.choice(v, len(v))) for _ in range(2000)]):.2f} (median; formal errors {np.median(m['e_part'][k]):.2f}, "
                  f"scatter {1.4826 * np.median(np.abs(v - np.median(v))):.2f}), uncorrected {np.median(m['slope'][k]):.2f}")
        return
    o, jobs = nss_table(), []
    for r in summ.itertuples():
        n = o.loc[r.source_id]
        jobs.append((int(r.source_id), images[r.source_id], float(cat.g[r.source_id]), float(r.s), float(r.f), n.period / 365.25,
                     float(n.eccentricity), r.T0_nss, thiele_innes(n)))
    with ProcessPoolExecutor(a.j) as ex:
        res = list(ex.map(one, jobs))
    t = Table(rows=res, names=["source_id", "beta", "beta_eff", "beta_raw", "s"])
    t.meta["part"] = PART
    t.write(D / "beta_eff.ecsv", overwrite=True)
    r = t["beta_eff"] / t["beta"]
    print(f"{len(t)} pairs; beta_eff / beta median {np.median(r):.3f} (10-90 % {np.percentile(r, 10):.3f}-{np.percentile(r, 90):.3f})")


if __name__ == "__main__":
    main()
