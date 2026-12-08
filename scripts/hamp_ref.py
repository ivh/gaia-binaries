"""Reference IPD harmonic amplitude of single stars per (|ecliptic latitude|, G), from the 0.1 % random sample.

    uv run scripts/hamp_ref.py            -> data/hamp_ref.ecsv, plus the relative amplitude of the pilot classes

A_rel = ipd_gof_harmonic_amplitude / median of single stars (RUWE < 1.2) in the same bin. The amplitude of
single stars depends strongly on ecliptic latitude (scan-angle coverage), so a fixed cut is meaningless.
"""
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, join
import astropy.units as u

BETA = np.array([0, 10, 20, 30, 45, 60, 90.01])
GB = np.array([0, 10, 11.5, 13.01])


def ref_table():
    t = join(Table.read("data/sample_g13_1e-3.ecsv"), Table.read("data/sample_g13_1e-3.astro.ecsv"), keys="source_id")
    beta = np.abs(SkyCoord(np.asarray(t["ra"]) * u.deg, np.asarray(t["dec"]) * u.deg).barycentrictrueecliptic.lat.deg)
    single = np.ma.filled(t["ruwe_as"], 9) < 1.2
    h = np.ma.filled(t["hamp_as"], np.nan); g = np.asarray(t["g"])
    rows = []
    for b0, b1 in zip(BETA[:-1], BETA[1:]):
        for g0, g1 in zip(GB[:-1], GB[1:]):
            m = single & (beta >= b0) & (beta < b1) & (g >= g0) & (g < g1) & np.isfinite(h)
            rows.append(dict(beta0=b0, beta1=b1, g0=g0, g1=g1, n=int(m.sum()), med=float(np.median(h[m])),
                             p90=float(np.percentile(h[m], 90)), p99=float(np.percentile(h[m], 99))))
    return Table(rows=rows)


def a_rel(hamp, beta_abs, g, ref):
    out = np.full(len(hamp), np.nan)
    for r in ref:
        m = (beta_abs >= r["beta0"]) & (beta_abs < r["beta1"]) & (g >= r["g0"]) & (g < r["g1"])
        out[m] = hamp[m] / r["med"]
    return out


if __name__ == "__main__":
    ref = ref_table(); ref.write("data/hamp_ref.ecsv", overwrite=True)
    print(ref["beta0", "beta1", "g0", "g1", "n", "med", "p90", "p99"])
