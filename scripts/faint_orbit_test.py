"""Do the images of the exoplanet candidates follow the orbit that Gaia measured in the astrometry?

    uv run scripts/faint_orbit_test.py orbits      # Thiele-Innes elements of the candidates -> data/faint/orbits.ecsv
    uv run scripts/faint_orbit_test.py run [-j 3] [--nulls]  # -> data/faint/orbit_test.ecsv; --nulls: the red nulls with the orbits of candidates -> orbit_test_nulls.ecsv

The photocentre moves on Gaia's orbit; if the companion is luminous, the two stars are apart along the same line, a factor K = 1 / (mass fraction - light fraction) wider. The only free parameters are K and f. The test compares the gain
in chi2 with that of the same orbit turned on the sky (11 angles) and shifted in phase (7 shifts): `rank` is the fraction of these 18 that do as well. A dark companion gives no gain, an LSF error no preference for the true orbit.
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from astropy.table import Table, join

sys.path.insert(0, str(Path(__file__).parent))
import fit_1d as F  # noqa: E402
import lsf_1d as M  # noqa: E402

ORB = M.OUT / "orbits.ecsv"
FT, SMAX = np.array([0.2, 0.4, 0.7, 1.0]), np.geomspace(4, 250, 60)  # flux ratios, largest separation [mas]


def orbits():
    from faint_candidates import query
    t = query("""SELECT n.source_id, n.solution_type AS nss_type, n.period, n.period_error, n.eccentricity, n.eccentricity_error, n.t_periastron, n.significance, n.a_thiele_innes AS tia, n.b_thiele_innes AS tib, n.f_thiele_innes AS tif, n.g_thiele_innes AS tig,
        n.semi_major_axis AS a_phot, n.semi_major_axis_error AS e_a_phot, n.inclination AS inc, n.arg_periastron AS om, n.pos_ascending_node AS node FROM gaiadr4.gaia_exoplanet_candidates AS c JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id = c.source_id""")
    f = lambda c: np.ma.filled(t[c].astype(float), np.nan); a, i, w, O = f("a_phot"), *(np.radians(f(c)) for c in ("inc", "om", "node")); C, S, ci = np.cos, np.sin, np.cos(i)
    ti = dict(tia=a * (C(w) * C(O) - S(w) * S(O) * ci), tib=a * (C(w) * S(O) + S(w) * C(O) * ci), tif=a * (-S(w) * C(O) - C(w) * S(O) * ci), tig=a * (-S(w) * S(O) + C(w) * C(O) * ci))
    both = np.isfinite(f("tia")) & np.isfinite(ti["tia"]); d = np.max([np.abs(ti[k] - f(k)) for k in ti], 0)[both] / a[both]
    print(f"{np.isfinite(f('tia')).sum()} with Thiele-Innes, {np.isfinite(ti['tia']).sum()} with Campbell elements; {both.sum()} with both: difference / a median {np.median(d) if both.any() else np.nan:.1e}, 99 % {np.percentile(d, 99) if both.any() else np.nan:.1e}")
    for k in ti:  # many solutions have the Campbell elements only
        t[k] = np.where(np.isfinite(f(k)), f(k), ti[k])
    t = t[np.isfinite(np.asarray(t["tia"], float))]; t = t[np.argsort(-np.ma.filled(t["significance"].astype(float), 0))]; t = t[np.unique(t["source_id"], return_index=True)[1]]; t.write(ORB, overwrite=True); print(len(t))


def sky_max(eccentricity, tia, tib, tif, tig):
    """Maximum sky separation in the units of the Thiele-Innes coefficients."""
    e, a, b, f, g = (np.asarray(z, float)[..., None] for z in (eccentricity, tia, tib, tif, tig))
    E = np.linspace(0, 2 * np.pi, 200)  # same sampling as the stored orbit scans
    x, y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
    return np.hypot(a * x + f * y, b * x + g * y).max(axis=-1)


def projected_size(semimajor, eccentricity, tia, tib, tif, tig):
    """Scale the apparent photocentre orbit to a given relative semi-major axis."""
    # The largest singular value of the Thiele-Innes matrix is the unprojected a.
    a = (np.hypot(tia + tig, tib - tif) + np.hypot(tia - tig, tib + tif)) / 2
    sky = sky_max(np.minimum(eccentricity, 0.95), tia, tib, tif, tig)
    return semimajor * sky / np.where(a > 0, a, np.nan)


def gains(s, r):
    """Gain per window and best (largest separation, f) for the true orbit, the turned and the shifted ones."""
    P, e, tp = r["period"] / 365.25, min(r["eccentricity"], 0.95), r["t_periastron"] / 365.25; o = []; ti = np.array([r[k] for k in ("tia", "tib", "tif", "tig")], float)
    size = sky_max(e, *ti)
    for turn, shift in [(0, 0)] + [(a, 0) for a in range(15, 180, 15)] + [(0, k / 8) for k in range(1, 8)]:
        x, y = F.kepler(P, e, tp + shift * P, s.t); dd, da = ti[0] * x + ti[2] * y, ti[1] * x + ti[3] * y; c, n = np.cos(np.radians(turn)), np.sin(np.radians(turn)); w = ((da * c + dd * n) * s.S + (dd * c - da * n) * s.C) / size
        g = np.array([[min(s.chi2(k * w, f).sum(), s.chi2(-k * w, f).sum() if f < 1 else np.inf) for f in FT] for k in SMAX])  # either star may be the one that leads the photocentre
        i = np.unravel_index(g.argmin(), g.shape); o.append((max((s.single - g.min()) / s.nwin, 0), SMAX[i[0]], FT[i[1]]))
    return np.array(o), size


def inject(o, r, size, f):
    """A second star of flux ratio f on the orbit r, `size` mas at its widest, drawn with the uncorrected v2 LSF (as in faint_inject.py)."""
    lib = M.LSF1D(M.V2); T = lib.profiles(o); x0, flux = M.single(T, lib.x, o["X"], o["P"], M.variance(o["P"], M.rate(o["G"])))[:2]; e = min(r["eccentricity"], 0.95); ti = np.array([r[k] for k in ("tia", "tib", "tif", "tig")], float)
    k = size / sky_max(e, *ti); x, y = F.kepler(r["period"] / 365.25, e, r["t_periastron"] / 365.25, o["year"] - F.TREF); th = np.deg2rad(o["th"]); w = k * ((ti[1] * x + ti[3] * y) * np.sin(th) + (ti[0] * x + ti[2] * y) * np.cos(th))
    c = f * np.clip(flux, 0, None)[:, None] * M.look(T, lib.x[0], lib.x[1] - lib.x[0], np.nan_to_num(o["X"] - (x0 + w)[:, None], nan=1e4)); rng = np.random.default_rng(int(o["src"][0]) % 2**32); return o | dict(P=o["P"] + rng.poisson(np.clip(c, 0, None)), G=o["G"] - 2.5 * np.log10(1 + f))


def one(job):
    import pyarrow.parquet as pq
    r, sid, g, c, folder, pair = job; os.nice(5); o = M.rows_to_windows(pq.read_table(M.OUT / folder / f"{sid}.parquet").to_pylist(), {sid: g}, {sid: c})
    if len(o["src"]) < 100:
        return None
    if pair:
        o = inject(o, r, *pair)
    s = F.Star(o, M.LSF1D()); q, size = gains(s, r); return dict(size_true=pair[0] if pair else np.nan, f_true=pair[1] if pair else np.nan, source_id=sid, orbit_of=r["source_id"], g=g, bp_rp=c, gain=q[0, 0], smax=q[0, 1], f=q[0, 2], a_scale=q[0, 1] / size, turned=np.median(q[1:12, 0]), shifted=np.median(q[12:, 0]), best_other=q[1:, 0].max(), rank=(q[1:, 0] >= q[0, 0]).mean(), rank_turned=(q[1:12, 0] >= q[0, 0]).mean(), rank_shifted=(q[12:, 0] >= q[0, 0]).mean())


def run(j, nulls, limit, add=False, pairs=False):
    t = Table.read(M.OUT / "candidates.ecsv")["source_id", "g", "bp_rp"]; t = join(t, Table.read(ORB), "source_id"); keys = ("source_id", "period", "eccentricity", "t_periastron", "tia", "tib", "tif", "tig"); rec = lambda r: {k: (int if k == "source_id" else float)(r[k]) for k in keys}; rng = np.random.default_rng(4)
    nulls = nulls or pairs
    if nulls:  # red nulls get the orbit of a random red candidate
        n = Table.read(M.ROOT / "selections/faint_red.ecsv"); n = n[n["role"] == "null"]; q = t[np.ma.filled(t["bp_rp"].astype(float), 0) > 1.7]; k = rng.choice(len(q), len(n)); jobs = [(rec(q[int(i)]), int(r["source_id"]), float(r["g"]), float(r["bp_rp"]), "red", (float(np.exp(rng.uniform(np.log(8), np.log(80)))), float(rng.uniform(0.3, 1))) if pairs else None) for i, r in zip(k, n)]
    else:
        jobs = [(rec(r), int(r["source_id"]), float(r["g"]), float(np.ma.filled(r["bp_rp"], np.nan)), "candidates", None) for r in t]
    jobs = [jobs[i] for i in rng.permutation(len(jobs))][:limit]
    f = M.OUT / f"orbit_test{'_pairs' if pairs else '_nulls' if nulls else ''}{f'_{limit}' if limit else ''}.ecsv"; old = Table.read(f) if add else []; done = set(old["source_id"].tolist()) if add else (); jobs = [x for x in jobs if x[1] not in done]; print(len(jobs), "to do", flush=True)
    with Pool(j) as p:
        o = [x for x in p.imap_unordered(one, jobs, chunksize=5) if x]
    o = [dict(zip(old.colnames, r)) for r in old] + o; Table(rows=o).write(f, overwrite=True); summary(f)


def pair_mass(g, parallax, bp_rp):
    """Total mass assumed for two similar stars [solar masses] and the photometric WD flag."""
    mg = g + 5 * np.log10(parallax) - 10
    wd = (mg > 9) & (mg > 10 + 2.6 * bp_rp)
    m = np.clip(10 ** (-0.095 * (mg - 4.7)), 0.09, 1.3)
    return np.where(wd, 2 * 0.65, 1.9 * m), wd


def expected_axis(mass, parallax, period):
    """Relative semi-major axis [mas] for total mass in solar units and period in days."""
    return parallax * (mass * (period / 365.25) ** 2) ** (1 / 3)


def luminous(gain, rank, size, expected):
    """The criterion for a luminous companion on Gaia's orbit; expected: largest separation of two equal stars with this period, distance and total light."""
    return (rank <= 0.17) & (gain > 0.25) & (np.abs(np.log(size / expected)) < np.log(1.5))


def summary(f):
    t = Table.read(f).to_pandas(); print(f.name, len(t), "stars; gain of the true orbit, share where it beats all 18 others (5 % by chance), median rank (0.5 by chance)")
    for a, b in ((0, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 1e9)):
        m = t[t.gain.between(a, b)]
        if len(m):
            print(f"  gain {a}-{b}: {len(m)}, first of 19: {(m['rank'] == 0).mean():.0%}, median rank {m['rank'].median():.2f}, against turned {m.rank_turned.median():.2f}, against shifted {m.rank_shifted.median():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["orbits", "run"]); ap.add_argument("-j", type=int, default=3); ap.add_argument("--nulls", action="store_true"); ap.add_argument("--limit", type=int); ap.add_argument("--pairs", action="store_true", help="the red nulls with an injected companion on the orbit -> orbit_test_pairs.ecsv"); ap.add_argument("--add", action="store_true", help="only the stars missing in the output"); a = ap.parse_args()
    orbits() if a.what == "orbits" else run(a.j, a.nulls, a.limit, a.add, a.pairs)
