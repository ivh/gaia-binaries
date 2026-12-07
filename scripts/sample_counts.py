"""Fetch a random_index sample of G < GMAX sources (selection columns only) for full-run count estimates.

usage: sample_counts.py OUT.ecsv [--frac 1e-3] [--gmax 13] [--tap esa|ari]
"""
import argparse
import time
from pathlib import Path

import pyvo
from astropy.table import Table

TAP = {"esa": "https://gea.esac.esa.int/tap-server/tap", "ari": "https://gaia.ari.uni-heidelberg.de/tap"}
N_GAIA_SOURCE = 2_000_000_000

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--frac", type=float, default=1e-3)
ap.add_argument("--gmax", type=float, default=13.0)
ap.add_argument("--tap", default="esa")
ap.add_argument("--chunks", type=int, default=40)
a = ap.parse_args()

svc = pyvo.dal.TAPService(TAP[a.tap])
nmax = int(a.frac * N_GAIA_SOURCE)
edges = [nmax * i // a.chunks for i in range(a.chunks + 1)]
parts = []
cache = Path(a.out).with_suffix(".chunks")
cache.mkdir(exist_ok=True)
for lo, hi in zip(edges[:-1], edges[1:]):
    cf = cache / f"{a.gmax}_{lo}_{hi}.ecsv"
    if cf.exists():
        parts.append(Table.read(cf))
        continue
    q = f"""SELECT g.source_id, g.random_index, g.ra, g.dec, g.l, g.b, g.phot_g_mean_mag AS g, g.bp_rp,
      g.parallax, g.parallax_error, g.ruwe, g.astrometric_gof_al AS gof, g.astrometric_excess_noise AS aen,
      g.astrometric_params, g.ipd_frac_multi_peak AS mp, g.ipd_frac_odd_win AS oddwin,
      g.ipd_gof_harmonic_amplitude AS hamp, g.ipd_frac_high_gof AS highgof, g.blended,
      g.astrometric_n_good_obs_al AS n_good, g.rv_nb_transits, g.radial_velocity_error AS rv_err,
      f.non_single_star AS nss, f.has_epoch_image, f.has_epoch_astrometry
    FROM gaiadr4.gaia_source AS g JOIN gaiadr4.all_source_flags AS f ON f.source_id = g.source_id
    WHERE g.random_index >= {lo} AND g.random_index < {hi} AND g.phot_g_mean_mag < {a.gmax}"""
    for attempt in range(5):
        try:
            t0 = time.time()
            t = svc.run_sync(q, maxrec=1_000_000, timeout=600).to_table()
            t.write(cf)
            print(f"{lo}-{hi}: {len(t)} rows, {time.time() - t0:.0f} s", flush=True)
            parts.append(t)
            break
        except Exception as e:
            print(f"{lo}-{hi}: attempt {attempt}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(30 * (attempt + 1))
    else:
        raise SystemExit("giving up")

from astropy.table import vstack

t = vstack(parts)
t.meta.update(frac=a.frac, gmax=a.gmax, random_index_max=nmax, tap=a.tap)
t.write(a.out, overwrite=True)
print(len(t), "rows ->", a.out)
