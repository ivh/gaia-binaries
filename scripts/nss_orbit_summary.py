"""Summary of the NSS-orbit test (scripts/nss_orbit_fit.py over data/epoch_image/nss_orbit_test).

    uv run scripts/nss_orbit_summary.py [CATALOGUE.parquet]

Mass ratios use the centroid response beta_eff where data/epoch_image/nss_orbit_test/beta_eff.ecsv exists
(scripts/nss_beta_eff.py; q_beta keeps the light-fraction value). Prints the agreement statistics and writes data/epoch_image/nss_orbit_test/summary.ecsv (one row per source, with
the dynamical total mass M = (a_rel/plx)^3 / P^2 from the NSS period and parallax and the image a_rel).
"""
import glob
import sys

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table, vstack

sys.path.insert(0, __import__("os").path.dirname(__file__))
import qvalue  # noqa: E402
from ingest import Q_DET, Q_MAP  # noqa: E402

D = "data/epoch_image/nss_orbit_test"
cat = sys.argv[1] if len(sys.argv) > 1 else "data/catalogue/fullrun.parquet"
r = vstack([Table.read(f) for f in glob.glob(f"{D}/[0-9]*.ecsv")]).to_pandas()
d = pd.read_parquet(cat, columns=["source_id", "cls", "detected", "g", "rho", "abs_g", "hamp_rel"])
o = pd.read_parquet("data/xmatch/nss_orbit.parquet")
o = o[o.solution_type.isin(["Orbital", "AstroSpectroSB1", "OrbitalAlternative"])]
o = o.sort_values("significance", ascending=False).drop_duplicates("source_id")[["source_id", "solution_type", "parallax"]]
r = r.merge(d, on="source_id").merge(o, on="source_id")
# The orbit validation predates the catalogue separation cut and includes two fits beyond it.
r["det"] = r.detected.astype(bool) | (r.cls == "outside_range")
# centroid response of the blend (scripts/nss_beta_eff.py): B = beta_eff - k; q_beta keeps the light-fraction value
be = Path(D) / "beta_eff.ecsv"
r["q_beta"] = r.q
if be.exists():
    r = r.merge(Table.read(be).to_pandas()[["source_id", "beta_eff"]], on="source_id", how="left")
    B_eff = r.beta_eff - r.k
    r["q"] = np.where((B_eff > 0) & (B_eff < 1), B_eff / (1 - B_eff), np.nan)
    print(f"q from beta_eff ({r.beta_eff.notna().sum()} pairs); without it q_beta")
r["gain_fix"] = (r.chi2_quad - r.chi2_fixed) / r.n_win
r["sig_fix"] = (r.chi2_single - r.chi2_fixed) / r.n_win
# detection of the NSS-shape pair: q at the catalogue position, with its own f and dchi2/win
r["q_fix"] = qvalue.qvalues(qvalue.load(Q_MAP), r.g, r.rho, r.f, r.sig_fix)
r["det_fix"] = r.q_fix < Q_DET
r["good"] = r.det & (r.s < 0) & r.det_fix
r["dP"] = (r.P_free - r.P_nss) / r.P_nss
r["M_dyn"] = (r.a_rel / r.parallax) ** 3 / r.P_nss ** 2
m1 = np.interp(r.abs_g, [0, 2, 3, 4, 5, 6, 7, 8], [3.0, 2.0, 1.5, 1.15, 0.9, 0.75, 0.62, 0.5])  # rough main sequence
r["M_ms"] = m1 * (1 + r.q.clip(0, 1.2))
for name, m in (("detected", r.det), ("not detected", ~r.det)):
    x = r[m]; y = x[x.good | (~x.det & (x.s < 0) & x.det_fix)]
    print(f"{name}: {len(x)}; NSS shape beats quad {np.mean(x.gain_fix > 0):.2f}; NSS-shape pair detected "
          f"{np.mean(x.det_fix):.2f}; physical sign {np.mean(x.s < 0):.2f}; consistent {len(y)}: free-fit shape "
          f"|corr|>0.9 {np.mean(y.ti_corr.abs() > 0.9):.2f}, |dP|<10% {np.mean(y.dP.abs() < 0.1):.2f}; q median {y.q.median():.2f} "
          f"(10-90% {y.q.quantile(.1):.2f}-{y.q.quantile(.9):.2f})")
g = r[r.good]
print(f"dynamical masses ({len(g)}): median {g.M_dyn.median():.2f} Msun (10-90% {g.M_dyn.quantile(.1):.2f}-{g.M_dyn.quantile(.9):.2f}); "
      f"M_dyn / M_ms median {np.nanmedian(g.M_dyn / g.M_ms):.2f} (25-75% {np.nanquantile(g.M_dyn / g.M_ms, .25):.2f}-{np.nanquantile(g.M_dyn / g.M_ms, .75):.2f})")
Table.from_pandas(r).write(f"{D}/summary.ecsv", overwrite=True)
