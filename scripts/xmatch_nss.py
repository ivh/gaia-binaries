"""Cross-match a target list with DR4 resolved pairs and NSS orbits (ESA TAP, anonymous upload). Network step:
run once per list (scripts/fetch_inputs.py); everything downstream reads the files.

uv run scripts/xmatch_nss.py data/targets/targets.ecsv data/xmatch
Writes resolved_pair.parquet (target as primary or secondary, with G of both), resolved_pair_orbit.parquet,
nss_orbit.parquet, nss_acceleration.parquet (nss_acceleration_astro: accelerations and jerks of the photocentre). Chunks of 40k ids keep results under the anonymous 50k-row cap.
"""
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from astroquery.gaia import Gaia

Gaia.ROW_LIMIT = -1
CHUNK = 40_000

RP = """p.source_id, p.source_id_secondary, p.solution_type, p.separation, p.position_angle,
  p.ra_diff, p.ra_diff_error, p.dec_diff, p.dec_diff_error, p.pmra_diff, p.pmra_diff_error, p.pmdec_diff,
  p.pmdec_diff_error, p.acceleration_ra_diff, p.acceleration_ra_diff_error, p.acceleration_dec_diff,
  p.acceleration_dec_diff_error, p.parallax, p.separation_au, p.physical_flags, p.flags,
  g1.phot_g_mean_mag AS g_primary, g2.phot_g_mean_mag AS g_secondary"""
QUERIES = {
    "resolved_pair": f"""SELECT u.source_id AS target, {RP} FROM tap_upload.ids AS u
        JOIN gaiadr4.nss_resolved_pair AS p ON (p.source_id = u.source_id OR p.source_id_secondary = u.source_id)
        LEFT JOIN gaiadr4.gaia_source AS g1 ON g1.source_id = p.source_id
        LEFT JOIN gaiadr4.gaia_source AS g2 ON g2.source_id = p.source_id_secondary""",
    "resolved_pair_orbit": """SELECT u.source_id AS target, o.* FROM tap_upload.ids AS u
        JOIN gaiadr4.resolved_pair_orbit AS o ON (o.source_id = u.source_id OR o.source_id_secondary = u.source_id)""",
    "nss_orbit": """SELECT o.source_id, o.solution_type, o.period, o.period_error, o.eccentricity, o.semi_major_axis,
        o.semi_major_axis_error, o.parallax, o.parallax_error, o.inclination, o.mass_ratio, o.significance,
        o.t_periastron, o.arg_periastron, o.pos_ascending_node,
        o.a_thiele_innes, o.b_thiele_innes, o.f_thiele_innes, o.g_thiele_innes, o.semi_amplitude_primary,
        o.semi_amplitude_secondary, o.flags
        FROM tap_upload.ids AS u JOIN gaiadr4.nss_two_body_orbit AS o ON o.source_id = u.source_id""",
    "nss_acceleration": """SELECT a.source_id, a.solution_type, a.significance, a.efficiency, a.flags, a.blended,
        a.parallax, a.parallax_error, a.pmra, a.pmra_error, a.pmdec, a.pmdec_error,
        a.acceleration_ra, a.acceleration_ra_error, a.acceleration_dec, a.acceleration_dec_error,
        a.derivative_acceleration_ra, a.derivative_acceleration_ra_error,
        a.derivative_acceleration_dec, a.derivative_acceleration_dec_error, a.acceleration_rho, a.ruwe
        FROM tap_upload.ids AS u JOIN gaiadr4.nss_acceleration_astro AS a ON a.source_id = u.source_id""",
}


def main(lst, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(lst, columns=["source_id"]) if str(lst).endswith(".parquet") else Table.read(lst).to_pandas()
    ids = np.unique(t["source_id"].to_numpy(np.int64))
    tmp = Path(tempfile.mkdtemp())
    for name, q in QUERIES.items():
        parts = []
        for i in range(0, len(ids), CHUNK):
            # keyed by the ids, not the chunk index: a later run with more fitted targets has different chunks
            key = hashlib.sha1(ids[i:i + CHUNK].tobytes() + q.encode()).hexdigest()[:12]  # ids and query
            cache = out / "chunks" / f"{name}_{key}.parquet"
            if not cache.exists():
                f = tmp / f"ids{i}.xml"
                Table({"source_id": ids[i:i + CHUNK]}).write(f, format="votable", overwrite=True)
                for attempt in range(5):
                    try:
                        t = Gaia.launch_job_async(q, upload_resource=str(f), upload_table_name="ids",
                                                  verbose=False).get_results()
                        break
                    except Exception as e:
                        print(f"{name} {i}: retry after {e!r}", flush=True)
                        time.sleep(30)
                else:
                    raise RuntimeError(f"{name} chunk {i} failed")
                assert len(t) < 50_000, f"{name} chunk {i}: {len(t)} rows, hit the cap"
                print(f"{name} {i}: {len(t)}", flush=True)
                cache.parent.mkdir(exist_ok=True)
                t.to_pandas().to_parquet(cache)
            parts.append(pd.read_parquet(cache))
        r = pd.concat(parts, ignore_index=True)
        r.columns = [c.lower() for c in r.columns]
        r.to_parquet(out / f"{name}.parquet")
        print(name, len(r), "rows for", len(ids), "targets", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
