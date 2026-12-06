"""Summarise pair fits to null sources (NSS orbits with expected relative separation << resolution).

    uv run scripts/null_summary.py RUNDIR [RUNDIR ...]
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

for d in sys.argv[1:]:
    rows = [Table.read(f)[0] for f in sorted(Path(d).glob("*_joint.ecsv"))]
    if not rows:
        continue
    dc = np.array([(r["chi2_single"] - r["chi2"]) / r["n_win"] for r in rows])
    rho = np.array([r["rho"] for r in rows]); pa = np.array([r["pa"] for r in rows]) % 180
    f = np.array([r["f"] for r in rows])
    print(f"{d}: N={len(rows)}  dchi2/window median {np.median(dc):.2f}, 90% {np.percentile(dc, 90):.2f}, max {dc.max():.2f}")
    print(f"   fitted rho: median {np.median(rho):.1f}, 90% {np.percentile(rho, 90):.1f}, max {rho.max():.1f} mas;  f median {np.median(f):.2f}")
    # preferred position angle? (scan-law leak of time-dependent LSF errors would cluster PA mod 180)
    z = np.exp(2j * np.deg2rad(pa)); R = abs(z.mean())
    print(f"   PA mod 180 clustering: mean resultant length R = {R:.2f} (Rayleigh p ~ {np.exp(-len(pa) * R**2):.2g})")
    for r, x in zip(rows, dc):
        if x > 1.5:
            print(f"   above pilot threshold: {r['target']} dchi2/win {x:.1f} rho {r['rho']:.1f} f {r['f']:.2f}")
