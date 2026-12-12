"""Calibration on DR4 resolved pairs (nss_resolved_pair, 160-250 mas): same epochs, no orbit extrapolation.

    uv run scripts/resolved_calib.py select selections/resolved_calib.ecsv     # TAP, stratified in G and dG
    uv run scripts/resolved_calib.py compare selections/resolved_calib.ecsv LIN_DIR QUAD_DIR [OUT.ecsv]

The fitted target is the brighter component in G; the DR4 relative position (secondary - primary, at J2017.5) is
flipped when the DR4 primary is the fainter one, and propagated to the fit's tref with the DR4 relative motion
(and acceleration where the solution has one). Model choice as in ingest.py (quad if gain > 0.5 per window).
"""
import sys
import time

import numpy as np
from astropy.table import Table

G_EDGES, DG_EDGES, PER_CELL, SEED = [7.0, 11.0, 13.0], [0.0, 1.0, 2.0, 3.0, 4.5], 15, 5
SKY, CHUNK = 200_000_000, 10_000_000  # random_index range searched: 10 % of gaia_source, in 0.5 % chunks
THR_QUAD = 0.5


def select(out):
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    # in two steps: the three-table join times out (HTTP 500) at ESA
    q = """SELECT p.source_id, p.source_id_secondary, p.solution_type, p.separation, p.position_angle,
      p.ra_primary, p.dec_primary, p.ra_diff, p.ra_diff_error, p.dec_diff, p.dec_diff_error,
      p.pmra_diff, p.pmra_diff_error, p.pmdec_diff, p.pmdec_diff_error,
      p.acceleration_ra_diff, p.acceleration_dec_diff, p.parallax,
      g1.phot_g_mean_mag AS g1, g1.bp_rp AS bp_rp1, g1.ipd_frac_multi_peak AS mp1
      FROM gaiadr4.nss_resolved_pair AS p JOIN gaiadr4.gaia_source AS g1 ON g1.source_id = p.source_id
      WHERE p.separation BETWEEN 160 AND 250 AND g1.phot_g_mean_mag BETWEEN 6 AND 13
        AND g1.random_index >= {lo} AND g1.random_index < {hi}"""
    from pathlib import Path
    from astropy.table import vstack
    parts, cache = [], Path("data/resolved_calib_chunks"); cache.mkdir(parents=True, exist_ok=True)
    for lo in range(0, SKY, CHUNK):  # small chunks: larger ones time out at ESA
        cf = cache / f"{lo}.ecsv"
        if not cf.exists():
            for attempt in range(4):
                try:
                    Gaia.launch_job_async(q.format(lo=lo, hi=lo + CHUNK), verbose=False).get_results().write(cf)
                    break
                except Exception as e:  # noqa: BLE001 — ESA returns intermittent HTTP 500
                    print(f"random_index {lo}: retry after {e!r}", flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                print(f"random_index {lo}: skipped", flush=True)
                continue
        parts.append(Table.read(cf))
        print(f"random_index {lo}: {len(parts[-1])}", flush=True)
    t = vstack(parts)
    t.rename_columns(t.colnames, [c.lower() for c in t.colnames])
    import tempfile
    f = tempfile.NamedTemporaryFile(suffix=".xml", delete=False).name
    Table({"source_id": t["source_id_secondary"]}).write(f, format="votable", overwrite=True)
    g2 = Gaia.launch_job_async("""SELECT g.source_id, g.phot_g_mean_mag AS g2, g.bp_rp AS bp_rp2 FROM tap_upload.ids AS u
        JOIN gaiadr4.gaia_source AS g ON g.source_id = u.source_id""", upload_resource=f, upload_table_name="ids",
        verbose=False).get_results()
    g2.rename_columns(g2.colnames, [c.lower() for c in g2.colnames])
    m = {int(a): (float(b), float(np.ma.filled(c, np.nan))) for a, b, c in zip(g2["source_id"], g2["g2"], g2["bp_rp2"])}
    t = t[[int(x) in m for x in t["source_id_secondary"]]]
    t["g2"] = [m[int(x)][0] for x in t["source_id_secondary"]]
    t["bp_rp2"] = [m[int(x)][1] for x in t["source_id_secondary"]]
    bright_is_1 = np.asarray(t["g1"]) <= np.asarray(t["g2"])
    t["target"] = np.where(bright_is_1, t["source_id"], t["source_id_secondary"])
    t["g"] = np.minimum(t["g1"], t["g2"])
    t["dg"] = np.abs(np.asarray(t["g2"]) - np.asarray(t["g1"]))
    t["bp_rp"] = np.where(bright_is_1, t["bp_rp1"], t["bp_rp2"])
    ok = (t["g"] >= G_EDGES[0]) & (t["g"] < G_EDGES[-1]) & ~(np.ma.filled(t["bp_rp"], 9.0) > 3)
    t = t[ok]
    rng = np.random.default_rng(SEED)
    pick = []
    for g0, g1 in zip(G_EDGES[:-1], G_EDGES[1:]):
        for d0, d1 in zip(DG_EDGES[:-1], DG_EDGES[1:]):
            idx = np.flatnonzero((t["g"] >= g0) & (t["g"] < g1) & (t["dg"] >= d0) & (t["dg"] < d1))
            pick += list(rng.permutation(idx)[:PER_CELL])
            print(f"G {g0}-{g1} dG {d0}-{d1}: {len(idx)} available, {min(len(idx), PER_CELL)} picked")
    s = t[sorted(pick)]
    s.write(out, overwrite=True)
    print(len(t), "candidates;", len(s), "picked ->", out)


def compare(sel, lin_dir, quad_dir, out=None):
    from pathlib import Path
    t = Table.read(sel)
    rows = []
    for r in t:
        fl, fq = Path(lin_dir) / f"{r['target']}_joint.ecsv", Path(quad_dir) / f"{r['target']}_joint.ecsv"
        if not (fl.exists() and fq.exists()):
            continue
        L, Q = Table.read(fl)[0], Table.read(fq)[0]
        quad = (L["chi2"] - Q["chi2"]) / L["n_win"] > THR_QUAD
        F = Q if quad else L
        sign = 1.0 if r["target"] == r["source_id"] else -1.0
        cosd = np.cos(np.radians(r["dec_primary"]))
        dra0, ddec0 = sign * r["ra_diff"] * cosd * 3.6e6, sign * r["dec_diff"] * 3.6e6
        tau = F["tref"] - 2017.5
        mra = np.nan_to_num(float(np.ma.filled(r["pmra_diff"], np.nan))); mde = np.nan_to_num(float(np.ma.filled(r["pmdec_diff"], np.nan)))
        ara = np.nan_to_num(float(np.ma.filled(r["acceleration_ra_diff"], np.nan))); ade = np.nan_to_num(float(np.ma.filled(r["acceleration_dec_diff"], np.nan)))
        dra = dra0 + sign * (mra * tau + 0.5 * ara * tau ** 2)
        ddec = ddec0 + sign * (mde * tau + 0.5 * ade * tau ** 2)
        rho_t, pa_t = np.hypot(dra, ddec), np.degrees(np.arctan2(dra, ddec)) % 360
        fit = np.array([F["dra*"], F["ddec"]]); tru = np.array([dra, ddec])
        flip = np.hypot(*(fit + tru)) < np.hypot(*(fit - tru))
        rows.append(dict(target=int(r["target"]), solution_type=str(r["solution_type"]), g=float(r["g"]), dg=float(r["dg"]),
                         mp1=float(np.ma.filled(r["mp1"], np.nan)), model="quad" if quad else "lin", tref=float(F["tref"]),
                         rho_dr4=rho_t, pa_dr4=pa_t, rho=float(F["rho"]), pa=float(F["pa"]) % 360,
                         dpos=float(np.hypot(*(fit - tru))), flipped=bool(flip),
                         drho_rel=(float(F["rho"]) - rho_t) / rho_t,
                         dpa=((float(F["pa"]) - pa_t + 180) % 360) - 180,
                         f=float(F["f"]), dg_fit=-2.5 * np.log10(float(F["f"])),
                         dmu=float(np.hypot(F["mu_ra*"] - sign * mra, F["mu_dec"] - sign * mde)),
                         dchi2_win=float((F["chi2_single"] - F["chi2"]) / F["n_win"])))
    c = Table(rows=rows)
    if out:
        c.write(out, overwrite=True)
    ok = ~c["flipped"]
    print(f"{len(c)} fitted; {np.sum(c['flipped'])} with the companion on the wrong side")
    print(f"good side: median |dpos| {np.median(c['dpos'][ok]):.1f} mas, drho/rho median {np.median(c['drho_rel'][ok]):+.3f} "
          f"rms {np.std(c['drho_rel'][ok]):.3f} (robust {1.4826 * np.median(np.abs(c['drho_rel'][ok] - np.median(c['drho_rel'][ok]))):.3f}), "
          f"PA rms {np.std(c['dpa'][ok]):.2f} deg (robust {1.4826 * np.median(np.abs(c['dpa'][ok])):.2f}), "
          f"dG_fit - dG median {np.median(c['dg_fit'][ok] - c['dg'][ok]):+.2f} rms {np.std(c['dg_fit'][ok] - c['dg'][ok]):.2f}, "
          f"median |dmu| {np.median(c['dmu'][ok]):.2f} mas/yr")
    return c


if __name__ == "__main__":
    {"select": lambda: select(sys.argv[2]), "compare": lambda: compare(*sys.argv[2:6])}[sys.argv[1]]()
