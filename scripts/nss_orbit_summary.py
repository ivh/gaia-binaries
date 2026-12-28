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
from paths import CATALOGUE  # noqa: E402
from ingest import Q_DET, Q_MAP  # noqa: E402

D = "data/epoch_image/nss_orbit_test"
cat = sys.argv[1] if len(sys.argv) > 1 else f"{CATALOGUE}/fullrun.parquet"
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
    response = Table.read(be).to_pandas()
    if "beta_raw" not in response:
        print("Legacy centroid slopes without the five astrometric terms. Rerun nss_beta_eff.py for updated ratios.")
    r = r.merge(response, on="source_id", suffixes=("", "_response"), validate="one_to_one", how="left")
    if not np.allclose(r.beta, r.f / (1 + r.f), rtol=1e-10, atol=0) or (
            "s_response" in r and not np.allclose(r.s, r.s_response, rtol=1e-10, atol=0)):
        raise ValueError("Stale centroid responses. Run nss_beta_eff.py on the current orbit fits.")
    r["B_beta"] = r.B
    r["B"] = r.beta_eff - r.k
    r["q"] = np.where((r.B > 0) & (r.B < 1), r.B / (1 - r.B), np.nan)
    print(f"q from beta_eff ({r.beta_eff.notna().sum()} pairs); without it q_beta")
r["gain_fix"] = (r.chi2_quad - r.chi2_fixed) / r.n_win
r["sig_fix"] = (r.chi2_single - r.chi2_fixed) / r.n_win
# detection of the NSS-shape pair: q at the catalogue position, with its own f and dchi2/win
r["q_fix"] = qvalue.qvalues(qvalue.load(Q_MAP), r.g, r.rho, r.f, r.sig_fix)
r["det_fix"] = r.q_fix < Q_DET
r["dP"] = (r.P_free - r.P_nss) / r.P_nss
r["candidate"] = r.det & (r.s < 0) & r.det_fix
r["compatible"] = (r.gain_fix > 0) & (r.dP.abs() < 0.1) & (r.ti_corr.abs() > 0.9)
r["good"] = r.candidate & r.compatible & (r.parallax > 0)
r["loss_free"] = (r.chi2_fixed - r.chi2_free) / r.n_win
r["M_dyn"] = (r.a_rel / r.parallax) ** 3 / r.P_nss ** 2
m1 = np.interp(r.abs_g, [0, 2, 3, 4, 5, 6, 7, 8], [3.0, 2.0, 1.5, 1.15, 0.9, 0.75, 0.62, 0.5])  # rough main sequence
r["M_ms"] = m1 * (1 + r.q.clip(0, 1.2))
for name, m in (("detected", r.det), ("not detected", ~r.det)):
    x = r[m]; y = x[(x.s < 0) & x.det_fix]
    print(f"{name}: {len(x)}; NSS shape beats quad {np.mean(x.gain_fix > 0):.2f}; NSS-shape pair detected "
          f"{np.mean(x.det_fix):.2f}; physical sign {np.mean(x.s < 0):.2f}; negative scale and detected {len(y)}: free-fit shape "
          f"|corr|>0.9 {np.mean(y.ti_corr.abs() > 0.9):.2f}, |dP|<10% {np.mean(y.dP.abs() < 0.1):.2f}; q median {y.q.median():.2f} "
          f"(10-90% {y.q.quantile(.1):.2f}-{y.q.quantile(.9):.2f})")
for name, m in (("detected below 40 mas", r.det & (r.rho < 40)), ("detected at 40 mas and above", r.det & (r.rho >= 40))):
    x = r[m]
    print(f"{name}: {len(x)}; NSS shape beats quad {np.mean(x.gain_fix > 0):.2f}; physical sign {np.mean(x.s < 0):.2f}")
g = r[r.good]
strict = g[g.loss_free <= 0.5]
print(f"{r.candidate.sum()} candidates, {(r.candidate & (r.gain_fix > 0)).sum()} beat quadratic, "
      f"{len(g)} retained after period, shape and parallax checks. "
      f"Also requiring free fit gain <=0.5/window: {len(strict)}, median mass {strict.M_dyn.median():.2f}")
print(f"dynamical masses ({len(g)}): median {g.M_dyn.median():.2f} Msun (10-90% {g.M_dyn.quantile(.1):.2f}-{g.M_dyn.quantile(.9):.2f}); "
      f"M_dyn / M_ms median {np.nanmedian(g.M_dyn / g.M_ms):.2f} (25-75% {np.nanquantile(g.M_dyn / g.M_ms, .25):.2f}-{np.nanquantile(g.M_dyn / g.M_ms, .75):.2f})")
Table.from_pandas(r).write(f"{D}/summary.ecsv", overwrite=True)
