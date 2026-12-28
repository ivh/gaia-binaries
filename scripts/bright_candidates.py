"""The orbit test of faint_orbit_test.py for the exoplanet candidates brighter than G = 13 (2-D windows).

    uv run scripts/bright_candidates.py list               # -> data/bright/candidates.ecsv
    uv run scripts/bright_candidates.py images K N         # shard K of N: our mirror for the stars of our lists, else DZA (set DZA_MAX_MBPS) -> data/bright/images/
    uv run scripts/bright_candidates.py run SET [-j 3]     # SET: candidates | nulls | pairs -> data/bright/orbit_SET.ecsv, resumable

nulls: low-RUWE stars of selections/nulls_v2.ecsv and red_v2.ecsv, each with the orbit of a candidate of similar colour; pairs: the same with an injected companion on that orbit. It is drawn with the
LSF of the fit; the real star brings the errors of the LSF with it.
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
from astropy.table import Table, join

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
NOISE = (0.012, 0.0027)  # A, B as measured on stars left out of the LSF (data/lsf_v2/build_c.log); the coefficients of the fitter, 0.023 and 0.0086, would hide the weak signals of narrow orbits
OUT = ROOT / "data/bright"; LIST, IMG = OUT / "candidates.ecsv", OUT / "images"


def candidates():
    from faint_candidates import query
    u = lambda t: t[np.unique(t["source_id"], return_index=True)[1]]
    c = u(query("SELECT source_id, gaia_candidate_id, origin, solution_type FROM gaiadr4.gaia_exoplanet_candidates"))
    g = u(query("""SELECT g.source_id, g.phot_g_mean_mag AS g, g.bp_rp, g.ra, g.dec, g.b, a.parallax, a.ruwe, a.ipd_frac_multi_peak AS mp, a.ipd_gof_harmonic_amplitude AS hamp FROM gaiadr4.gaia_exoplanet_candidates AS c
        JOIN gaiadr4.gaia_source AS g ON g.source_id = c.source_id JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = c.source_id WHERE g.phot_g_mean_mag <= 13"""))
    t = join(g, c, "source_id"); have = {}
    for f in ("targets", "control_list"):
        x = Table.read(ROOT / f"data/targets/{f}.ecsv"); have |= dict(zip(x["source_id"].tolist(), x["tile"].tolist()))
    t["tile"] = [str(have.get(int(s), "")) for s in t["source_id"]]; OUT.mkdir(parents=True, exist_ok=True); t.write(LIST, overwrite=True); o = Table.read(ROOT / "data/faint/orbits.ecsv")["source_id"]
    print(len(t), "candidates with G <= 13,", np.isin(t["source_id"], o).sum(), "with an orbit,", (t["tile"] != "").sum(), "in our own lists")


def sample(least=12.0):
    """Keep the original apastron preselection for the downloads and random orbit donors."""
    from faint_orbit_test import expected_axis, pair_mass, projected_size
    t = join(Table.read(LIST), Table.read(ROOT / "data/faint/orbits.ecsv")["source_id", "period", "eccentricity", "t_periastron", "tia", "tib", "tif", "tig"], "source_id"); f = lambda c: np.ma.filled(t[c].astype(float), np.nan)
    mass, _ = pair_mass(f("g"), f("parallax"), f("bp_rp"))
    a = expected_axis(mass, f("parallax"), f("period"))
    e = f("eccentricity")
    t["expected"] = projected_size(a, e, *(f(k) for k in ("tia", "tib", "tif", "tig")))
    return t[a * (1 + np.nan_to_num(e)) > least]


def images(k, n):
    import dza
    from full_run import from_mirror
    IMG.mkdir(parents=True, exist_ok=True); t = sample(); t = t[np.argsort(~(t["bp_rp"] > 1.7), kind="stable")][k::n]; left, t0 = [], time.time()
    for i, r in enumerate(t):
        s = int(r["source_id"]); tile = "" if r["tile"] is np.ma.masked else str(r["tile"])
        if not (IMG / f"{s}.parquet").exists() and (not tile or from_mirror(tile, [s], IMG)):
            left.append(s)
        if i % 100 == 0:
            print(f"mirror {i} of {len(t)}, {len(left)} for DZA, {time.time() - t0:.0f} s", flush=True)
    for i in range(0, len(left), 20):
        try:
            dza.fetch("EpochImage", left[i:i + 20], str(IMG))
        except Exception as e:  # noqa: BLE001
            print("FAILED", left[i], repr(e)[:150], flush=True)
        print(f"DZA {min(i + 20, len(left))} of {len(left)}, {time.time() - t0:.0f} s", flush=True)


class LSF2D:
    """The LSF of joint_fit.py, with the interface of lsf_1d.LSF1D."""

    def __init__(self, g):
        from lsf_v2_release import LSF2
        n = "bright" if g < 11 else "faint"; self.lib = LSF2(ROOT / f"lsf/v2/gaia_dr4_empirical_lsf_v2_{n}.fits"); self.x = np.arange(-650, 650.5, 1.0)

    def profiles(self, o):
        a = zip(*(o[k].tolist() for k in ("fov", "row", "strip", "gate", "year")), o["Q"].tolist(), o["c"].tolist())
        return np.array([self.lib.function(*w)(self.x) for w in a])


def windows(path, g, c):
    """Windows of lsf.read_windows as arrays; without saturated ones and those with flagged gates."""
    import lsf as L
    sid = int(Path(path).stem); L._COLOURS = {sid: c}; lib = LSF2D(g).lib; w = [x for x in L.read_windows(path) if len(x["p"]) == 18 and x["Q"] < 3 and not int(x["gate"]) & 0xF0 and np.isfinite(x["p"]).all()]; o = {k: np.array([x[k] for x in w]) for k in ("fov", "row", "strip", "gate", "year", "tid", "Q")}
    n = len(w); return o | dict(src=np.full(n, sid), th=np.array([x["theta"] for x in w]), X=np.array([x["x"] for x in w], float).reshape(n, 18), P=np.array([x["p"] for x in w], float).reshape(n, 18), n=np.full(n, 18), G=np.full(n, g), c=np.full(n, c), F=o["Q"] * 1e6, A=np.full(n, NOISE[0]), B=np.full(n, NOISE[1]))


def inject(o, r, size, f, lib):
    """A second star of flux ratio f on the orbit r, `size` mas at its widest, drawn with the LSF of the fit."""
    import fit_1d as F
    import lsf_1d as M
    from faint_orbit_test import sky_max
    T = lib.profiles(o); e = min(r["eccentricity"], 0.95); ti = np.array([r[k] for k in ("tia", "tib", "tif", "tig")]); x0, flux = M.single(T, lib.x, o["X"], o["P"], F.weights(o))[:2]; k = size / sky_max(e, *ti)
    x, y = F.kepler(r["period"] / 365.25, e, r["t_periastron"] / 365.25, o["year"] - F.TREF); th = np.deg2rad(o["th"]); w = k * ((ti[1] * x + ti[3] * y) * np.sin(th) + (ti[0] * x + ti[2] * y) * np.cos(th))
    add = f * np.clip(flux, 0, None)[:, None] * M.look(T, lib.x[0], lib.x[1] - lib.x[0], o["X"] - (x0 + w)[:, None])  # the charge stays that of the star, at which its image was taken: with that of the pair the fit would expect a broader core, which hides narrow pairs
    return o | dict(P=o["P"] + np.random.default_rng(int(o["src"][0]) % 2**32).poisson(np.clip(add, 0, None)), F=o["F"] * (1 + f), G=o["G"] - 2.5 * np.log10(1 + f))


def one(job):
    import fit_1d as F
    from faint_orbit_test import gains
    r, sid, path, g, c, pair, out = job; os.nice(5); fn = Path(out) / f"{sid}.json"; sig = f"{F.VERSION}-{LSF2D(g).lib.meta['CODE']}"
    if fn.exists() and json.loads(fn.read_text()).get("sig") == sig:
        return 0
    o = windows(path, g, c); d = dict(sig=sig, source_id=sid, orbit_of=r["source_id"], g=g, bp_rp=c, expected=r["expected"], nwin=len(o["src"]))
    if len(o["src"]) >= 100:
        if pair:
            o = inject(o, r, *pair, LSF2D(g)); d |= dict(size_true=pair[0], f_true=pair[1], expected=pair[0])
        s = F.Star(o, LSF2D(g)); q, amp = gains(s, r); l = F.row(s, "linear", F.fit(s, ("linear",))["linear"])
        d |= dict(gain=q[0, 0], size=q[0, 1], f=q[0, 2], best_other=q[1:, 0].max(), rank=float((q[1:, 0] >= q[0, 0]).mean()), chi_single=s.single / s.dof, dropped=s.dropped, free_gain=float(l["gain"]), free_rho=float(l["rho"]), free_f=float(l["f"]))
    fn.with_suffix(".tmp").write_text(json.dumps(d)); fn.with_suffix(".tmp").rename(fn); return 1


def nulls():
    t = Table.read(ROOT / "selections/nulls_v2.ecsv"); a = [(int(r["source_id"]), ROOT / f"data/epoch_image/nulls_v2/{r['source_id']}.parquet", float(r["g"]), float(r["bp_rp"])) for r in t if r["kind"] == "lowruwe" and 6 < r["g"] < 13]
    return a + [(int(r["source_id"]), ROOT / f"data/epoch_image/red_v2/{r['source_id']}.parquet", float(r["g"]), float(r["bp_rp"])) for r in Table.read(ROOT / "selections/red_v2.ecsv") if r["ruwe"] < 1.2]


def run(what, j):
    keys = ("source_id", "period", "eccentricity", "t_periastron", "tia", "tib", "tif", "tig", "expected"); t = sample(); rec = lambda r: {k: (int if k == "source_id" else float)(r[k]) for k in keys}; out = OUT / what; out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(9)
    if what == "candidates":
        jobs = [(rec(r), int(r["source_id"]), IMG / f"{r['source_id']}.parquet", float(r["g"]), float(r["bp_rp"]), None) for r in t if r["bp_rp"] is not np.ma.masked]
    else:  # orbit of a candidate of similar colour
        col = np.ma.filled(t["bp_rp"].astype(float), 9); jobs = []
        for sid, p, g, c in nulls():
            k = rng.choice(np.argsort(np.abs(col - c))[:60]); jobs.append((rec(t[int(k)]), sid, p, g, c, (float(np.exp(rng.uniform(np.log(8), np.log(80)))), float(rng.uniform(0.3, 1))) if what == "pairs" else None))
    jobs = [(*x, str(out)) for x in jobs if x[2].exists()]; n, t0 = 0, time.time(); print(len(jobs), what, flush=True)
    with Pool(j) as p:
        for k, x in enumerate(p.imap_unordered(one, jobs, chunksize=4)):
            n += x
            if k % 200 == 199:
                print(k + 1, f"{time.time() - t0:.0f} s", flush=True)
    collect(what, t)


def collect(what, t):
    """Recompute expected separations even when reusing fits from before the projection correction."""
    o = [json.loads(f.read_text()) for f in (OUT / what).glob("*.json")]
    expected = dict(zip(t["source_id"], t["expected"]))
    for x in o:
        x["expected"] = x["size_true"] if "size_true" in x else expected[x["orbit_of"]]
    c = list(dict.fromkeys(k for x in o for k in x)); Table({k: [x.get(k, np.nan) for x in o] for k in c}).write(OUT / f"orbit_{what}.ecsv", overwrite=True); print(len(o), "written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["list", "images", "run"]); ap.add_argument("arg", nargs="*"); ap.add_argument("-j", type=int, default=3); a = ap.parse_args()
    {"list": candidates, "images": lambda: images(int(a.arg[0]), int(a.arg[1])), "run": lambda: run(a.arg[0], a.j)}[a.what]()
