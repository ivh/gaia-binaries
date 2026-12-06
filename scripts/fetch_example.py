"""First look at Gaia DR4: TAP query + DataLink epoch data for one source.

    uv run scripts/fetch_example.py [source_id]

Default source is Gaia BH3 (DR4 4318465066420528000).
Writes to data/<source_id>/.
"""

import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy.table import Table
from astroquery.gaia import Gaia

Gaia.ROW_LIMIT = -1
TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
DATALINK = "https://gea.esac.esa.int/data-server/data"

sid = int(sys.argv[1]) if len(sys.argv) > 1 else 4318465066420528000
out = Path("data") / str(sid)
out.mkdir(parents=True, exist_ok=True)

# --- 1. catalogue rows via TAP (sync is fine for small results; use launch_job_async for >2000 rows)
src = Gaia.launch_job(
    f"""SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmdec, ruwe,
               astrometry_origin, phot_g_mean_mag, bp_rp, radial_velocity, radial_velocity_origin,
               teff, logg, mh, phot_variable_flag
        FROM gaiadr4.gaia_source WHERE source_id = {sid}"""
).get_results()
src.pprint(max_width=200)

nss = Gaia.launch_job(
    f"""SELECT solution_type, period, period_error, eccentricity, semi_major_axis,
               inclination, semi_amplitude_primary, significance, flags
        FROM gaiadr4.nss_two_body_orbit WHERE source_id = {sid}"""
).get_results()
if len(nss):
    print("\nNSS two-body solution(s):")
    nss.pprint(max_width=200)


# --- 2. epoch data via DataLink.
# astroquery's Gaia.load_data(ids, data_release='Gaia DR4', retrieval_type=...) also works,
# but the raw endpoint is simpler to debug while the server is under post-release load.
def datalink(rtype, fmt="csv"):
    params = dict(RETRIEVAL_TYPE=rtype, ID=sid, RELEASE="Gaia DR4", FORMAT=fmt,
                  DATA_STRUCTURE="DATAMODEL_GAIA", VALID_DATA="false")
    for attempt in range(6):  # server resets connections a lot under post-release load
        try:
            r = requests.get(DATALINK, params=params, timeout=600)
            r.raise_for_status()
            break
        except requests.exceptions.ConnectionError as e:
            print(f"  {rtype}: {e.__class__.__name__}, retry {attempt + 1}")
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"DataLink {rtype} failed")
    blob = r.content
    if blob[:2] == b"PK":  # some retrieval types come zipped
        with zipfile.ZipFile(BytesIO(blob)) as z:
            blob = z.read(z.namelist()[0])
    fn = out / f"{rtype.lower()}.{fmt}"
    fn.write_bytes(blob)
    return Table.read(fn, format="ascii.csv") if fmt == "csv" else Table.read(fn)


def arr(cell):
    """DATAMODEL_GAIA csv stores per-CCD arrays as '(a, b, ...)' strings."""
    if np.ma.is_masked(cell) or cell in ("", None):
        return np.array([])
    return np.array([float(x) if x.strip() not in ("", "null") else np.nan
                     for x in str(cell).strip("()").split(",")])


ea = datalink("EPOCH_ASTROMETRY")
print(f"\nepoch_astrometry: {len(ea)} transits, columns: {ea.colnames}")

# Per-CCD arrays (SM, AF1..AF9). Times: ns TCB since J2010.0. Local-plane coords w,z in mas
# about (ra0, dec0); model w = Δα* sinθ + Δδ cosθ + ϖ f_AL + (μα* sinθ + μδ cosθ) τ.
def stack(col):
    return np.array([np.resize(arr(c), 10) if len(arr(c)) else np.full(10, np.nan) for c in ea[col]])


t_yr = 2010.0 + stack("obs_time_tcb") * 1e-9 / (365.25 * 86400)
w = stack("centroid_pos_al")
# AGIS adds agis_source_excess_noise in quadrature to reproduce its weights; leave it out,
# otherwise any orbital/binary signal gets absorbed and chi2 looks fine.
sw = stack("centroid_pos_error_al")
theta = np.deg2rad(stack("scan_pos_angle"))
pf = np.repeat(np.asarray(ea["parallax_factor_al"], float)[:, None], 10, axis=1)
used = np.array([[str(x).strip().lower() == "true" for x in np.resize(str(c).strip("()").split(","), 10)]
                 for c in ea["used_by_agis_al"]])
ok = used & np.isfinite(w) & np.isfinite(sw) & (sw > 0) & (np.abs(w) < 1e5)

tau = t_yr - 2017.5
A = np.stack([np.sin(theta), np.cos(theta), pf, np.sin(theta) * tau, np.cos(theta) * tau], axis=-1)
p, *_ = np.linalg.lstsq(A[ok] / sw[ok, None], w[ok] / sw[ok], rcond=None)
resid = np.where(ok, w - A @ p, np.nan)
print("5-par fit: dra*, ddec [mas], plx [mas], pmra, pmdec [mas/yr] =", np.round(p, 3))
print(f"{ok.sum()} CCD obs used; chi2/dof = {np.nansum((resid / sw)**2) / (ok.sum() - 5):.2f}")

# per-transit means for plotting
t_tr = np.nanmean(np.where(ok, t_yr, np.nan), axis=1)
r_tr = np.nanmean(resid, axis=1)
e_tr = 1 / np.sqrt(np.nansum(np.where(ok, sw**-2, 0), axis=1))

try:
    ep = datalink("EPOCH_PHOTOMETRY")
    print(f"epoch_photometry: {len(ep)} rows, columns: {ep.colnames[:15]} ...")
except Exception as e:  # noqa: BLE001
    ep = None
    print("epoch photometry failed:", e)

fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
axs[0].errorbar(t_tr, r_tr, e_tr, fmt=".", ms=3)
axs[0].text(0.01, 0.95, "1-D AL residuals: scan angle changes per transit, so no clean orbit curve",
            transform=axs[0].transAxes, va="top", fontsize=8)
axs[0].set_ylabel("AL residual to 5-par fit [mas]")
axs[0].set_title(f"Gaia DR4 {sid}")
if ep is not None:
    # unlike epoch astrometry: one value per FoV transit, time in days (TCB) since J2010.0
    for band, c in [("g", "k"), ("bp", "C0"), ("rp", "C3")]:
        m = np.ma.filled(ep[f"{band}_mag"].astype(float), np.nan)
        tb = np.ma.filled(ep[f"{band}_obs_time"].astype(float), np.nan)
        axs[1].plot(2010.0 + tb / 365.25,
                    m - np.nanmedian(m), ".", c=c, ms=3, label=band.upper())
    axs[1].legend()
    axs[1].invert_yaxis()
    axs[1].set_ylabel("mag − median")
axs[1].set_xlabel("epoch [yr]")
fig.tight_layout()
fig.savefig(out / "overview.png", dpi=120)
print(f"\nwrote {out}/")
