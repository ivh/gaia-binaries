"""Choose linear vs. quadratic relative motion per source from the data, and collect the chosen fits.

    uv run scripts/choose_model.py LIN_DIR QUAD_DIR OUT_DIR [--thr 0.5]

The quadratic (acceleration) model is kept if it lowers chi2 by more than THR per window. THR = 0.5
lies just above the largest improvement seen for 24 unresolvable high-RUWE NSS-orbit nulls (0.48).
"""
import argparse
import shutil
from pathlib import Path

from astropy.table import Table

ap = argparse.ArgumentParser()
ap.add_argument("lin"); ap.add_argument("quad"); ap.add_argument("out")
ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for fl in sorted(Path(a.lin).glob("*_joint.ecsv")):
    fq = Path(a.quad) / fl.name
    if not fq.exists():
        continue
    rl, rq = Table.read(fl)[0], Table.read(fq)[0]
    gain = (rl["chi2"] - rq["chi2"]) / rl["n_win"]
    pick = fq if gain > a.thr else fl
    shutil.copy(pick, out / fl.name)
    print(f"{fl.name.split('_')[0]:>20s} {str(rl['orb6']):12s} gain/win {gain:6.2f} -> {'quad' if pick == fq else 'lin'}")
