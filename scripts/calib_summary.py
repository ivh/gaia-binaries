"""Collate joint-fit results for ORB6 calibration pairs: Gaia epoch-image positions vs ORB6.

    uv run scripts/calib_summary.py data/epoch_image/calibrun
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, vstack

d = Path(sys.argv[1])
tabs = [Table.read(f) for f in sorted(d.glob("*_joint.ecsv"))]
if not tabs:
    sys.exit("no results")
t = vstack(tabs)
meta = Table.read("data/calib_targets.ecsv")
gm = {str(s): (g, p_, v2 - v1) for s, g, p_, v1, v2 in zip(meta["source_id"], meta["g"], meta["P"], meta["v1"], meta["v2"])}

rows = []
for r in t:
    g, P, dmv = gm.get(str(r["target"]), (np.nan, np.nan, np.nan))
    fit = np.array([r["dra*"], r["ddec"]]); orb = np.array([r["orb_dra"], r["orb_ddec"]])
    sgn = 1 if np.hypot(*(fit - orb)) <= np.hypot(*(fit + orb)) else -1  # A/B ambiguity
    o = sgn * orb; om = sgn * np.array([r["orb_mura"], r["orb_mudec"]])
    rho_o = np.hypot(*o); pa_o = np.degrees(np.arctan2(o[0], o[1])) % 360
    dpa = (r["pa"] - pa_o + 180) % 360 - 180
    rows.append(dict(name=r["orb6"], G=g, P=P, dmV=dmv, n_tr=r["n_tr"], f=r["f"], tref=r["tref"],
                     rho=r["rho"], rho_orb=rho_o, drho=r["rho"] - rho_o, drho_rel=(r["rho"] - rho_o) / rho_o,
                     pa=r["pa"], pa_orb=pa_o, dpa=dpa, dpos=np.hypot(*(fit - o)),
                     dmu=np.hypot(r["mu_ra*"] - om[0], r["mu_dec"] - om[1]), mirrored=sgn < 0,
                     chi2_red=r["chi2"] / r["dof"], dchi2_single=r["chi2_single"] - r["chi2"],
                     dchi2_track=(r["chi2_orb6track"] - r["chi2"]) if "chi2_orb6track" in r.colnames else np.nan))
s = Table(rows=rows)
s.sort("rho_orb")
for c in ("G", "f", "tref", "rho", "rho_orb", "drho", "drho_rel", "pa", "pa_orb", "dpa", "dpos", "dmu", "chi2_red", "dchi2_single", "dmV", "dchi2_track"):
    s[c].format = ".2f" if c in ("drho_rel", "f", "chi2_red", "dmV") else ".1f"
s.pprint(max_width=250, max_lines=60)
ok = s["dpos"] < 50
print(f"\nN={len(s)}; within 50 mas: {ok.sum()}")
print(f"  drho/rho: median {np.median(s['drho_rel'][ok]):+.3f}, robust rms {1.4826 * np.median(np.abs(s['drho_rel'][ok] - np.median(s['drho_rel'][ok]))):.3f}")
print(f"  dPA: median {np.median(s['dpa'][ok]):+.1f} deg, robust rms {1.4826 * np.median(np.abs(s['dpa'][ok] - np.median(s['dpa'][ok]))):.1f} deg")
print(f"  |dpos|: median {np.median(s['dpos'][ok]):.1f} mas;  |dmu|: median {np.median(s['dmu'][ok]):.1f} mas/yr")
s.write(d / "calib_summary.ecsv", overwrite=True)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
ax[0].plot(s["rho_orb"], s["rho"], "o")
lim = [40, max(220, np.nanmax(s["rho"]) + 10)]
ax[0].plot(lim, lim, "k:")
for r in s:
    ax[0].annotate(r["name"].strip(), (r["rho_orb"], r["rho"]), fontsize=6)
ax[0].set_xlabel("ORB6 ρ at mean data epoch [mas]"); ax[0].set_ylabel("Gaia epoch-image ρ [mas]")
ax[1].plot(s["rho_orb"], s["dpa"], "o")
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlabel("ORB6 ρ [mas]"); ax[1].set_ylabel("PA(Gaia) − PA(ORB6) [deg]")
fig.suptitle("DR4 epoch-image pair fits vs ORB6 (data after 2018)")
fig.tight_layout(); fig.savefig(d / "calib_summary.png", dpi=110)
print("wrote", d / "calib_summary.png")
