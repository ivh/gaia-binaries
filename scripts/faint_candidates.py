"""Pair fits to the Gaia exoplanet and low-mass companion candidates with G > 13 (step 3 of docs/faint_extension.md).

    uv run scripts/faint_candidates.py list            # -> data/faint/candidates.ecsv
    uv run scripts/faint_candidates.py images K N      # shard K of N, DZA mirror -> data/faint/candidates/; set DZA_MAX_MBPS
    uv run scripts/faint_candidates.py nulls [-j 3]    # the same fits to single stars of the template fields -> data/faint/null_fits/
    uv run scripts/faint_candidates.py red [-j 3]      # and to the M dwarfs of faint_red.py -> data/faint/red_fits/
    uv run scripts/faint_candidates.py fit [-j 3]      # -> data/faint/candidate_fits/

Every fit carries the signature of the fitter and the LSF; fits with another one are made again.
"""
import argparse
import io
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import requests
from astropy.table import Table, join

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path(__file__).resolve().parent.parent / "data" / "faint"
LIST, IMG = OUT / "candidates.ecsv", OUT / "candidates"
TAP = "https://gea.esac.esa.int/tap-server/tap/sync"


def query(q):
    for k in range(12):  # CSV: pyvo cannot parse some of the string columns
        r = requests.get(TAP, params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", MAXREC=100000, QUERY=q), timeout=300)
        if r.ok and r.text.startswith("source_id"):
            return Table.read(io.BytesIO(r.content), format="ascii.csv", fill_values=[("", "0"), ("null", "0")])
        print("  retry", r.status_code, r.text[:200].replace("\n", " "), flush=True); time.sleep(5 * (k + 1))
    raise SystemExit("archive not available")


def candidates():
    c = query("SELECT source_id, gaia_candidate_id, origin, solution_type FROM gaiadr4.gaia_exoplanet_candidates")
    g = query("""SELECT g.source_id, g.phot_g_mean_mag AS g, g.bp_rp, g.ra, g.dec, g.b, a.parallax, a.ruwe, a.ipd_frac_multi_peak AS mp, a.ipd_gof_harmonic_amplitude AS hamp
        FROM gaiadr4.gaia_exoplanet_candidates AS c JOIN gaiadr4.gaia_source AS g ON g.source_id = c.source_id JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = c.source_id WHERE g.phot_g_mean_mag > 13""")
    n = query("""SELECT n.source_id, n.solution_type AS nss_type, n.period, n.period_error, n.eccentricity, n.semi_major_axis AS a_phot, n.semi_major_axis_error AS e_a_phot, n.significance, n.parallax AS plx_nss
        FROM gaiadr4.gaia_exoplanet_candidates AS c JOIN gaiadr4.nss_two_body_orbit AS n ON n.source_id = c.source_id""")
    print(len(c), "candidates,", len(np.unique(c["source_id"])), "stars;", len(g), "rows with G > 13;", len(n), "orbits")
    u = lambda t: t[np.unique(t["source_id"], return_index=True)[1]]
    t = join(join(u(g), u(c), "source_id"), u(n), "source_id", join_type="left"); t.sort("source_id"); t.write(LIST, overwrite=True); return t


def images(k, n):
    import dza
    ids = [int(s) for s in Table.read(LIST)["source_id"]][:]; ids = [s for s in np.array_split(ids, n)[k].tolist() if not (IMG / f"{s}.parquet").exists()]; t0 = time.time()
    IMG.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(ids), 20):
        try:
            dza.fetch("EpochImage", ids[i:i + 20], str(IMG))
        except Exception as e:  # noqa: BLE001 -- resumable, the rest should not wait
            print("FAILED", ids[i], repr(e)[:200], flush=True)
        print(f"shard {k}: {min(i + 20, len(ids))} of {len(ids)}, {time.time() - t0:.0f} s", flush=True)


def current(fn):
    """Is there a fit made with the present fitter and LSF?"""
    import fit_1d as F
    return fn.exists() and json.loads(fn.read_text()).get("sig") == F.signature()


def fit_star(rows, s, lib, out):
    """Linear and quadratic fits of one star -> json; s: id, g, c."""
    import fit_1d as F
    import lsf_1d as M
    fn = out / f"{s['id']}.json"
    if current(fn):
        return 0
    o = M.rows_to_windows(rows, {s["id"]: s["g"]}, {s["id"]: s["c"]}); r = dict(id=s["id"], g=s["g"], c=s["c"], nwin=len(o["src"]), sig=F.signature())
    if len(o["src"]) >= 100:
        st = F.Star(o, lib)
        if st.nwin >= 80:
            r |= {m: {k: v if isinstance(v, str) else float(v) for k, v in F.row(st, m, x).items()} for m, x in F.fit(st, ("linear", "quad")).items()}
    fn.with_suffix(".tmp").write_text(json.dumps(r)); fn.with_suffix(".tmp").rename(fn); return 1


def null_field(job):
    import lsf_1d as M
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    name, stars = job; os.nice(10); out = OUT / "null_fits"; stars = [s for s in stars if not current(out / f"{s['id']}.json")]
    if not stars:
        return name, 0
    t = pq.read_table(OUT / "fields" / f"{name}.parquet"); by = {}
    for r in t.filter(pc.is_in(t["source_id"], pa.array([s["id"] for s in stars]))).to_pylist():
        by.setdefault(r["source_id"], []).append(r)
    lib = M.LSF1D(); return name, sum(fit_star(by[s["id"]], s, lib, out) for s in stars if s["id"] in by)


def nulls(j, normal=250, red=700):
    """Single stars of the template fields: up to `normal` per magnitude with BP-RP < 1.7, and up to `red` redder ones. Half of them were templates of the LSF, which has far fewer parameters than stars."""
    t = []
    for f in sorted((OUT / "fields").glob("*.ecsv")):
        q = Table.read(f); d = {k: np.ma.filled(q[k].astype(float), np.nan) for k in ("g", "bp_rp", "ruwe", "mp")}; ok = (d["g"] > 13) & (d["g"] < 19.5) & (d["ruwe"] < 1.12) & (d["mp"] == 0) & np.isfinite(d["bp_rp"])
        t += [(f.stem, int(i), float(g), float(c)) for i, g, c in zip(q["source_id"][ok], d["g"][ok], d["bp_rp"][ok])]
    rng = np.random.default_rng(8); t = [t[i] for i in rng.permutation(len(t))]; pick = [x for m in range(13, 20) for x in [x for x in t if x[3] < 1.7 and m <= x[2] < m + 1][:normal]] + sorted((x for x in t if x[3] >= 1.7), key=lambda x: (x[3] < 2.5, x[2]))[:red]
    print(len(pick), "nulls,", sum(x[3] >= 2.5 for x in pick), "with BP-RP > 2.5", flush=True); jobs = {}; (OUT / "null_fits").mkdir(exist_ok=True); t0 = time.time()
    for f, i, g, c in pick:
        jobs.setdefault(f, []).append(dict(id=i, g=g, c=c))
    jobs = [(f, v[k::3]) for f, v in jobs.items() for k in range(3)]
    with Pool(j) as p:
        for name, n in p.imap_unordered(null_field, jobs, chunksize=1):
            print(name, n, f"{time.time() - t0:.0f} s", flush=True)


def fit_candidates(job):
    stars, IMG, out = job
    import lsf_1d as M
    import pyarrow.parquet as pq
    os.nice(10); lib, n = M.LSF1D(), 0
    for s in stars:
        f = IMG / f"{s['id']}.parquet"
        if f.exists() and not current(out / f"{s['id']}.json"):
            n += fit_star(pq.read_table(f).to_pylist(), s, lib, out)
    return n


def fit(j, table=LIST, img=IMG, out=OUT / "candidate_fits"):
    t = Table.read(table); out.mkdir(exist_ok=True); s = [dict(id=int(r["source_id"]), g=float(r["g"]), c=float(r["bp_rp"]) if r["bp_rp"] is not np.ma.masked else np.nan) for r in t]; t0 = time.time(); n = 0
    with Pool(j) as p:
        for k in p.imap_unordered(fit_candidates, [(s[i::len(s) // 20 + 1], img, out) for i in range(len(s) // 20 + 1)]):
            n += k; print(n, f"{time.time() - t0:.0f} s", flush=True)


def red(j):
    """The M dwarfs of faint_red.py, training stars and nulls."""
    fit(j, "selections/faint_red.ecsv", OUT / "red", OUT / "red_fits")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("what", choices=["list", "images", "nulls", "fit", "red"]); ap.add_argument("shard", nargs="*", type=int); ap.add_argument("-j", type=int, default=3); a = ap.parse_args()
    {"list": candidates, "images": lambda: images(*a.shard), "nulls": lambda: nulls(a.j), "fit": lambda: fit(a.j), "red": lambda: red(a.j)}[a.what]()
