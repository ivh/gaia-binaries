"""Summarise blind pair fits for a pilot sample (new candidates, known WDS pairs, single-star nulls).

    uv run scripts/pilot_summary.py data/epoch_image/pilotrun data/pilot_targets.ecsv
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table, join

d = Path(sys.argv[1])
rows = [Table.read(f) for f in sorted(d.glob("*_joint.ecsv"))]
res = Table(rows=[dict(r[0]) for r in rows]) if rows else Table()
res["source_id"] = [int(x) for x in res["target"]]
meta = Table.read(sys.argv[2])
t = join(meta, res, keys="source_id")
t["dchi2"] = t["chi2_single"] - t["chi2"]
t["dchi2_per_win"] = t["dchi2"] / t["n_win"]
t["dchi2_mirror"] = t["chi2_opp"] - t["chi2"]
t["rho_au"] = t["rho"] / t["parallax"]
for c, fmt in (("g", ".2f"), ("parallax", ".1f"), ("ruwe", ".1f"), ("rho", ".1f"), ("pa", ".1f"), ("f", ".2f"),
               ("dchi2", ".0f"), ("dchi2_per_win", ".1f"), ("dchi2_mirror", ".0f"), ("rho_au", ".2f"), ("e_rho", ".1f")):
    t[c].format = fmt
t.sort(["kind", "dchi2_per_win"])
t["source_id", "kind", "wds", "g", "parallax", "ruwe", "n_tr", "rho", "e_rho", "pa", "f", "rho_au", "dchi2", "dchi2_per_win", "dchi2_mirror"].pprint(max_width=250, max_lines=60)
nul = t[t["kind"] == "null"]
if len(nul):
    thr = np.max(nul["dchi2_per_win"])
    print(f"\nnull max dchi2/window = {thr:.1f};  null rho: {np.round(nul['rho'], 0).tolist()}")
    for k in ("new", "wds_close"):
        s = t[t["kind"] == k]
        print(f"{k}: {np.sum(s['dchi2_per_win'] > 3 * thr)} of {len(s)} above 3x null max")
t.write(d / "pilot_summary.ecsv", overwrite=True)
