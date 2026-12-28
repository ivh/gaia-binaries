"""Compare the full-run fits with refits using wide seeds (joint_fit --wide): how often the default search ended in
a wrong minimum because the companion lies beyond 250 mas.

    uv run scripts/wide_compare.py LIST.ecsv ROOT [--fits fits_wide] [--cat FULLRUN.parquet]

Per source (lin model): chi2 gain per window (old - wide; >= 0 by construction, the wide seeds are a superset) and
the position change. A source counts as moved if the wide solution is a different minimum: |dpos| > max(10 mas,
10 % of rho) after allowing for the mirror, and the gain exceeds --gain per window.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from paths import CATALOGUE

ap = argparse.ArgumentParser()
ap.add_argument("list"); ap.add_argument("root")
ap.add_argument("--fits", default="fits_wide"); ap.add_argument("--cat", default=f"{CATALOGUE}/fullrun.parquet")
ap.add_argument("--gain", type=float, default=0.1)
ap.add_argument("--out")
a = ap.parse_args()
root = Path(a.root)
cat = pd.read_parquet(a.cat).set_index("source_id")
rows = []
for sid in Table.read(a.list)["source_id"]:
    sid = int(sid)
    fo, fw = root / "fits" / "lin" / f"{sid}_joint.ecsv", root / a.fits / "lin" / f"{sid}_joint.ecsv"
    if not (fo.exists() and fw.exists()):
        continue
    o, w = Table.read(fo)[0], Table.read(fw)[0]
    po, pw = np.array([o["dra*"], o["ddec"]]), np.array([w["dra*"], w["ddec"]])
    dpos = min(np.hypot(*(po - pw)), np.hypot(*(po + pw)))
    c = cat.loc[sid]
    rows.append(dict(source_id=sid, g=float(c["g"]), cls=c["cls"], model=c["model"], n_win=int(o["n_win"]),
                     rho_old=float(o["rho"]), f_old=float(o["f"]), rho_new=float(w["rho"]), f_new=float(w["f"]),
                     gain=(float(o["chi2"]) - float(w["chi2"])) / int(o["n_win"]), dpos=dpos,
                     dchi2_old=(float(o["chi2_single"]) - float(o["chi2"])) / int(o["n_win"]),
                     dchi2_new=(float(w["chi2_single"]) - float(w["chi2"])) / int(w["n_win"])))
d = pd.DataFrame(rows)
d["moved"] = (d.dpos > np.maximum(10, 0.1 * d.rho_old)) & (d.gain > a.gain)
if a.out:
    Table.from_pandas(d).write(a.out, overwrite=True)
n = len(d)
print(f"{n} sources compared; gain < 0 (numerical): {(d.gain < -1e-6).sum()}")
print(f"identical (gain < 1e-3): {(d.gain < 1e-3).sum()} ({100 * (d.gain < 1e-3).mean():.1f} %)")
m = d[d.moved]
print(f"moved to a different, better minimum: {len(m)} ({100 * len(m) / n:.2f} %; binomial 1-sigma "
      f"{100 * np.sqrt(len(m) * (1 - len(m) / n)) / n:.2f} %)")
if len(m):
    q = lambda x: np.percentile(x, [10, 50, 90]).round(1)
    print("  old rho", q(m.rho_old), " new rho", q(m.rho_new), " old f", q(m.f_old), " new f", q(m.f_new))
    print("  gain/win", q(m.gain), " old dchi2/win", q(m.dchi2_old), " new", q(m.dchi2_new))
    print("  by class:", m.cls.value_counts().to_dict(), " of", d.cls.value_counts().to_dict())
    print("  new rho > 250 mas:", (m.rho_new > 250).sum())
small = d[~d.moved & (d.gain > a.gain)]
print(f"better but same place (gain > {a.gain}, dpos small): {len(small)}")
