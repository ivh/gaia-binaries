"""Test sets for validating the pair fit at G = 11-13 (TAP on ARI): templates, injection hosts, NSS-orbit nulls
and faint ORB6 calibration pairs.

    uv run scripts/faint_sets.py

Writes data/faint_templates.ecsv (all candidate templates, column 'host' marks the left-out injection hosts),
data/faint_nulls.ecsv, data/faint_orb6.ecsv and data/faint_orb6_names.ecsv (source_id, name for --names).
"""
import sys
from pathlib import Path

import numpy as np
import pyvo
from astropy.coordinates import SkyCoord
from astropy.table import Table, join, unique, vstack
import astropy.units as u

sys.path.insert(0, str(Path(__file__).parent))
import orb6  # noqa: E402

TAPS = [pyvo.dal.TAPService("https://gaia.ari.uni-heidelberg.de/tap"), pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")]
FIELDS = [(326.26, 12.17), (357.94, -6.60)]  # A 1223 and A 2700 template fields
GBINS = [11.0, 11.5, 12.0, 12.5, 13.0]
PER_BIN, N_HOSTS, N_NULLS = 8, 8, 24
rng = np.random.default_rng(7)


def q(adql, tries=6):
    import time
    for k in range(tries):
        try:
            return TAPS[k % 2].run_sync(adql, maxrec=200_000, timeout=600).to_table()
        except Exception as e:  # noqa: BLE001  (both servers are intermittently overloaded)
            print(f"  TAP attempt {k} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(20 * (k + 1))
    raise RuntimeError("TAP failed")


def inlist(select, ids, chunk=800):
    ids = [int(x) for x in ids]
    if not ids:
        raise ValueError("empty id list")
    parts = [q(f"{select} WHERE source_id IN ({','.join(map(str, ids[i:i + chunk]))})") for i in range(0, len(ids), chunk)]
    return vstack(parts) if parts else Table()


# ---------------------------------------------------------------- templates (and hosts)
tabs = []
for ra0, de0 in FIELDS:
    # single-table queries only: joins on the big tables time out on both TAP servers
    field = q(f"""SELECT source_id, ra, dec, phot_g_mean_mag AS g, bp_rp, ruwe, ipd_frac_multi_peak AS mp,
        ipd_gof_harmonic_amplitude AS hamp, phot_variable_flag AS var FROM gaiadr4.gaia_source
        WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0}, {de0}, 1.5)) AND phot_g_mean_mag < 17""")
    print(f"  field query: {len(field)} rows", flush=True)
    c = SkyCoord(np.asarray(field["ra"]) * u.deg, np.asarray(field["dec"]) * u.deg)
    idx, d2, _ = c.match_to_catalog_sky(c, nthneighbor=2)
    gm = np.asarray(field["g"], float)
    # nearest neighbour within 3" and brighter than G+4 would sit in or next to the window
    crowded = (d2.arcsec < 3) & (gm[idx] < gm + 4)
    ok = ((gm >= 11) & (gm < 13) & (np.ma.filled(field["ruwe"], 9) < 1.15) & (np.ma.filled(field["mp"], 9) == 0)
          & ~crowded
          & np.array([str(v).strip('"') == "NON_VARIABLE" for v in field["var"]])
          & (np.ma.filled(field["bp_rp"], 0) > 0.5) & (np.ma.filled(field["bp_rp"], 9) < 1.5))
    cand = field[ok]
    fl = inlist("SELECT source_id, non_single_star AS nss FROM gaiadr4.all_source_flags", cand["source_id"])
    nssd = dict(zip(fl["source_id"], np.ma.filled(fl["nss"], 1)))
    cand = cand[[nssd.get(sid, 1) == 0 for sid in cand["source_id"]]]
    cand["field"] = f"{ra0:.0f}{de0:+.0f}"
    for lo, hi in zip(GBINS[:-1], GBINS[1:]):
        m = np.flatnonzero((cand["g"] >= lo) & (cand["g"] < hi))
        tabs.append(cand[rng.choice(m, size=min(PER_BIN, len(m)), replace=False)])
    print(f"field {ra0},{de0}: {len(field)} stars G<17, {ok.sum()} template candidates at G 11-13")
tpl = vstack(tabs)
tpl["host"] = False
# hosts: spread in G and colour, alternating fields
order = np.lexsort((tpl["bp_rp"], tpl["g"]))
tpl["host"][order[np.linspace(0, len(tpl) - 1, N_HOSTS).astype(int)]] = True
tpl.write("data/faint_templates.ecsv", overwrite=True)
print(f"templates: {len(tpl)} ({tpl['host'].sum()} held out as hosts), G {tpl['g'].min():.1f}-{tpl['g'].max():.1f}")

# ---------------------------------------------------------------- NSS-orbit nulls
# ~4 % of the sky by source_id range (source_id encodes the HEALPix position)
nn = q("""SELECT source_id, solution_type, period, parallax FROM gaiadr4.nss_two_body_orbit
    WHERE source_id < 300000000000000000 AND parallax BETWEEN 2 AND 25 AND period < 3000""")
st = np.array([str(s).strip('"') for s in nn["solution_type"]])
nn = nn[np.isin(st, ["Orbital", "AstroSpectroSB1"])]
# relative separation for an assumed total mass of 1.5 Msun
nn["arel_mas"] = np.asarray(nn["parallax"]) * (1.5 * (np.asarray(nn["period"]) / 365.25) ** 2) ** (1 / 3)
nn = nn[nn["arel_mas"] < 12]
print(f"  NSS orbits with arel < 12 mas in the source_id range: {len(nn)}", flush=True)
gs = inlist("SELECT source_id, phot_g_mean_mag AS g, bp_rp FROM gaiadr4.gaia_source", nn["source_id"])
nn = join(nn, gs, keys="source_id")
nn = nn[(nn["g"] >= 11) & (nn["g"] <= 13)]
asa = inlist("SELECT source_id, ruwe, ipd_frac_multi_peak AS mp, ipd_gof_harmonic_amplitude AS hamp "
             "FROM gaiadr4.all_source_astrometry", nn["source_id"])
nn = join(nn, asa, keys="source_id")
nn = nn[(np.ma.filled(nn["ruwe"], 0) > 3) & (np.ma.filled(nn["mp"], 9) <= 2)]
nn = nn[rng.choice(len(nn), size=min(N_NULLS, len(nn)), replace=False)]
nn["kind"] = "nss_null"
nn.write("data/faint_nulls.ecsv", overwrite=True)
print(f"nulls: {len(nn)}, G {nn['g'].min():.1f}-{nn['g'].max():.1f}, arel {nn['arel_mas'].min():.1f}-{nn['arel_mas'].max():.1f} mas, "
      f"RUWE {nn['ruwe'].min():.1f}-{nn['ruwe'].max():.1f}")

# ---------------------------------------------------------------- faint ORB6 pairs
t = orb6.parse("data/orb6orbits.txt")
r, _ = orb6.rho_theta({k: np.asarray(t[k], float) for k in ("P", "T0", "e", "omega", "Node", "i", "a")},
                      np.full(len(t), 2017.5))
v1 = np.asarray(t["v1"], float); gr = np.asarray(t["grade"], float); last = np.asarray(t["last"], float)
m = (v1 > 10.5) & (v1 < 13.5) & (r > 0.04) & (r < 0.2) & (np.asarray(t["P"], float) > 5) & (gr <= 3) & (last >= 2015)
cands = t[m]
cands["rho2017"] = r[m]
rows = []
for c in cands:
    res = q(f"""SELECT source_id, ra, dec, phot_g_mean_mag AS g, bp_rp, ruwe, parallax FROM gaiadr4.gaia_source
        WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {c['ra']}, {c['dec']}, {6 / 3600}))""")
    if len(res) == 0:
        print(f"  {c['name']}: no DR4 source within 6\"")
        continue
    b = res[np.argmin(res["g"])]
    if b["g"] > 13:
        print(f"  {c['name']}: brightest DR4 source G={b['g']:.2f} > 13, skipped")
        continue
    rows.append(dict(source_id=int(b["source_id"]), name=c["name"], g=float(b["g"]), bp_rp=float(np.ma.filled(b["bp_rp"], np.nan)),
                     ruwe=float(np.ma.filled(b["ruwe"], np.nan)), v1=float(c["v1"]), v2=float(c["v2"]), P=float(c["P"]),
                     rho2017=float(c["rho2017"]), grade=float(c["grade"]), n_match=len(res)))
o = unique(Table(rows=rows), keys="source_id")
o.write("data/faint_orb6.ecsv", overwrite=True)
o["source_id", "name"].write("data/faint_orb6_names.ecsv", overwrite=True)
print(f"faint ORB6: {len(o)} matched, G {o['g'].min():.1f}-{o['g'].max():.1f}, BP-RP {np.nanmin(o['bp_rp']):.2f}-{np.nanmax(o['bp_rp']):.2f}")
print(o["name", "g", "bp_rp", "ruwe", "P", "rho2017", "n_match"])
