"""G-dependent detection thresholds from in-sample nulls: full-run targets with an astrometric NSS orbit
(Orbital, AstroSpectroSB1) whose predicted relative separation a(1+e) < 10 mas cannot hold a resolvable pair.

    uv run scripts/det_threshold.py CATALOGUE.parquet selections/det_threshold.ecsv

CATALOGUE from ingest.py (needs nss_type, nss_rmax, flag, warn; suspect fits, red stars and LPVs are left out). Per flux-ratio regime (f >= 0.1, f < 0.1), G bins are
merged until each holds >= N_MIN nulls; the threshold on dchi2/window is the (1 - FAR) quantile of the nulls, but at
least THR_FLOOR. Nulls with an accepted orbit are biased towards clean images, so these thresholds are optimistic.
"""
import sys

import numpy as np
import pandas as pd
from astropy.table import Table

FAR, N_MIN, RMAX, F_FAINT = 0.005, 250, 10.0, 0.1
# f < 0.1 without floor: injections into these nulls (data/epoch_image/inject_nss_faint) recover f = 0.05-0.1 at
# 60-130 mas with ~10 % misplaced fits; the unreliable corners get warn faint_close / faint_wide in ingest.py
THR_FLOOR = {"bright_companion": 1.0, "faint_companion": 0.0}
EDGES = [5.0, 9.0, 11.0, 11.5, 12.0, 12.5, 13.5]  # 11 = library split; finer bins make the 0.5 % quantile an order statistic


def nulls(cat):
    c = cat[(cat["status"] == "ok") & cat["nss_type"].isin(["Orbital", "AstroSpectroSB1"])
            & (cat["nss_rmax"].astype(float) < RMAX)]
    return c[~c["flag"].astype(bool) & ~c["warn"].str.contains("red|lpv") & c["dchi2_win"].notna()]


def merged_bins(g, edges):
    out, lo = [], edges[0]
    for hi in edges[1:]:
        if np.sum((g >= lo) & (g < hi)) >= N_MIN or hi == edges[-1]:
            out.append([lo, hi]); lo = hi
    if len(out) > 1 and np.sum((g >= out[-1][0]) & (g < out[-1][1])) < N_MIN:
        out[-2][1] = out.pop()[1]
    return out


def main(cat_path, out_path):
    n = nulls(pd.read_parquet(cat_path))
    g, dchi2, f = n["g"].astype(float).to_numpy(), n["dchi2_win"].astype(float).to_numpy(), n["f"].astype(float).to_numpy()
    rows = []
    for regime, m in (("bright_companion", f >= F_FAINT), ("faint_companion", f < F_FAINT)):
        for lo, hi in merged_bins(g[m], EDGES):
            s = m & (g >= lo) & (g < hi)
            q = float(np.quantile(dchi2[s], 1 - FAR))
            rows.append((regime, lo, hi, int(s.sum()), q, max(q, THR_FLOOR[regime])))
    t = Table(rows=rows, names=["regime", "g0", "g1", "n_null", "q_null", "thr"])
    t.meta["comments"] = [f"dchi2/window thresholds: {1 - FAR:.3f} quantile of {len(n)} in-sample NSS nulls "
                          f"(nss_rmax < {RMAX} mas), floors {THR_FLOOR}; regime split at f = {F_FAINT}"]
    t["q_null"].format = t["thr"].format = ".2f"
    t.write(out_path, overwrite=True)
    t.pprint_all()


if __name__ == "__main__":
    main(*sys.argv[1:3])
