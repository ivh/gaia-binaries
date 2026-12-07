"""Bootstrap errors of the calibration fits against the offsets from ORB6, and the systematic floor.

    uv run scripts/boot_summary.py LIN_DIR QUAD_DIR [--thr 0.5] [--out boot_summary.ecsv]

Both directories hold joint_fit.py results run with --nboot. The model is chosen per pair as in
choose_model.py. Writes a table (name, n_tr, dpos, e_formal, e_boot, eb_rho, eb_pa, z_ra, z_dec) and prints
the statistics quoted in the paper (Sect. Uncertainties).
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import brentq
from scipy.stats import chi2 as chi2dist

ap = argparse.ArgumentParser()
ap.add_argument("lin"); ap.add_argument("quad")
ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--out")
a = ap.parse_args()

rows = []
for fl in sorted(Path(a.lin).glob("*_joint.ecsv")):
    L, Q = Table.read(fl)[0], Table.read(Path(a.quad) / fl.name)[0]
    r = Q if (L["chi2"] - Q["chi2"]) / L["n_win"] > a.thr else L
    fit = np.array([r["dra*"], r["ddec"]]); o = np.array([r["orb_dra"], r["orb_ddec"]])
    if np.hypot(*(fit + o)) < np.hypot(*(fit - o)):  # A/B ambiguity
        o = -o
    d = fit - o
    rows.append(dict(name=" ".join(r["orb6"].split()), n_tr=r["n_tr"], dpos=np.hypot(*d),
                     e_formal=np.hypot(r["e_dra*"], r["e_ddec"]), e_boot=np.hypot(r["eb_dra*"], r["eb_ddec"]),
                     eb_rho=r["eb_rho"], eb_pa=r["eb_pa"], ex=r["eb_dra*"], ey=r["eb_ddec"],
                     z_ra=d[0] / r["eb_dra*"], z_dec=d[1] / r["eb_ddec"], dx=d[0], dy=d[1]))
t = Table(rows=rows)
if a.out:
    t.write(a.out, overwrite=True)

ratio = t["e_boot"] / t["e_formal"]
print(f"{len(t)} pairs; e_boot/e_formal median {np.median(ratio):.1f}; e_boot {t['e_boot'].min():.1f}-{t['e_boot'].max():.1f} mas "
      f"(median {np.median(t['e_boot']):.1f}); largest: {t['name'][np.argmax(t['e_boot'])]} (n_tr {t['n_tr'][np.argmax(t['e_boot'])]})")
k = t[t["name"] != "HU 1320"]
z = np.r_[k["z_ra"], k["z_dec"]]
print(f"without HU 1320: median |z| per axis {np.median(np.abs(z)):.1f}")


def d2(sys_):
    return (k["dx"] ** 2 / (k["ex"] ** 2 + sys_**2)) + (k["dy"] ** 2 / (k["ey"] ** 2 + sys_**2))


med2 = chi2dist.ppf(0.5, 2)
s_fit = brentq(lambda s_: np.median(d2(s_)) - med2, 0.0, 10.0)
print(f"floor that makes the median D^2 equal to the chi2_2 median: {s_fit:.2f} mas per axis")
for s_ in (1.0, round(s_fit, 1)):
    D = d2(s_)
    beyond = [n for n, v in zip(k["name"], D) if v > chi2dist.ppf(0.99, 2)]
    print(f"  sigma_sys = {s_:.1f}: median D^2 {np.median(D):.2f} (chi2_2 median {med2:.2f}); beyond 99 %: {beyond}")
