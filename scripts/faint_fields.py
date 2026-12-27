"""Template fields for the LSF of 1-D windows: all stars of one parquet row group (a patch of sky) each.

    uv run --with astropy-healpix scripts/faint_fields.py choose   # -> data/faint/fields.ecsv, spread over ecliptic latitude, |b| > 25 deg
    uv run scripts/faint_fields.py images K N                      # fields k = K mod N, ~90 MB each; set DZA_MAX_MBPS
    uv run scripts/faint_fields.py stars K N                       # G, colour, RUWE and IPD columns of their stars with G < 20
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import dza  # noqa: E402

OUT = Path("data/faint"); LIST = OUT / "fields.ecsv"
BETA = [0, 10, 20, 30, 45, 60, 90]


def choose():
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy_healpix import HEALPix
    hp = HEALPix(nside=2**12, order="nested", frame="icrs"); rows = []
    for f in sorted((dza.ROOT / "index").glob("EpochImage-*.json")):
        for i, m in enumerate(json.loads(f.read_text())["members"]):
            for j, g in enumerate(m["row_groups"]):
                if g["rows"] > 100_000:
                    rows.append((f.stem.split("-", 1)[1], i, j, g["lo"], g["hi"], g["n"] / 1e6))
    t = Table(rows=rows, names=("tile", "member", "group", "lo", "hi", "mb"))
    p = hp.healpix_to_skycoord((np.array(t["lo"]) >> 35)); q = hp.healpix_to_skycoord((np.array(t["hi"]) >> 35))
    t["ra"], t["dec"], t["b"], t["ecl_lat"], t["size"] = p.ra.deg, p.dec.deg, p.galactic.b.deg, p.barycentrictrueecliptic.lat.deg, p.separation(q).deg
    t = t[(np.abs(t["b"]) > 25) & (t["size"] < 3)]
    rng = np.random.default_rng(13); beta = np.abs(t["ecl_lat"]); pick = []
    for lo, hi in zip(BETA[:-1], BETA[1:]):
        for sky in (t["ecl_lat"] > 0, t["ecl_lat"] < 0):
            pick.append(rng.choice(np.flatnonzero((beta >= lo) & (beta < hi) & sky)))
    t[pick].write(LIST, overwrite=True); print(len(rows), "row groups"); print(t[pick])


def images(r):
    import pyarrow.parquet as pq
    f = OUT / "fields" / f"{r['tile']}_{r['member']}_{r['group']}.parquet"
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    d = dza.index_tile("EpochImage", str(r["tile"])); m = d["members"][r["member"]]; s = dza.Sparse(d["url"], m["off"], m["size"])
    s.prefetch(*m["footer"]); p = pq.ParquetFile(s); cols = dza.COLUMNS["EpochImage"]
    for a, n in dza.column_ranges(p.metadata, r["group"], cols):
        s.prefetch(a, n)
    pq.write_table(p.read_row_group(r["group"], columns=cols), f.with_suffix(".tmp")); f.with_suffix(".tmp").rename(f)
    print(f.name, f"{time.time() - t0:.0f} s", flush=True)


def stars(r):
    import pyvo
    f = OUT / "fields" / f"{r['tile']}_{r['member']}_{r['group']}.ecsv"
    for k in range(6):
        if f.exists():
            return
        try:
            t = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap").run_sync(
                f"""SELECT g.source_id, g.phot_g_mean_mag AS g, g.bp_rp, g.parallax, a.ruwe, a.ipd_frac_multi_peak AS mp, a.ipd_gof_harmonic_amplitude AS hamp
                FROM gaiadr4.gaia_source AS g JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = g.source_id
                WHERE g.source_id BETWEEN {r['lo']} AND {r['hi']} AND g.phot_g_mean_mag < 20""", maxrec=100_000).to_table()
            t.write(f); print(f.name, len(t), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f.name, str(e)[:150], flush=True); time.sleep(6 * (k + 1))


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        OUT.mkdir(parents=True, exist_ok=True); choose()
    else:
        for r in Table.read(LIST)[int(sys.argv[2])::int(sys.argv[3])]:
            {"images": images, "stars": stars}[sys.argv[1]](r)
