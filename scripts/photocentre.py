"""Photocentre acceleration from DR4 epoch astrometry vs relative acceleration from the epoch-image pair fit.

    uv run scripts/photocentre.py EPOCH_ASTROMETRY.parquet IMAGE_JOINT.ecsv [--colour]
                                  [--beta-eff IMAGE_WINDOWS TEMPLATE_DIR]

--colour adds the AGIS pseudocolour term (C - nu_eff_used) * colour_factor_al as a free nuisance parameter.
--beta-eff: the centroid of a partly resolved blend follows the companion less than the light centroid does.
For every window of the target we build the blend (fitted Delta(t), f, the window's LSF), fit the single-star
LSF and pass its shift through the same weighted acceleration fit as the matched epoch centroids.
The error of k includes the error of the image acceleration (bootstrap std if present, else 5x formal).

For a bound pair (barycentre unaccelerated) the photocentre moves as (beta - B) * Delta(t), with
beta = f/(1+f) the light fraction and B = q/(1+q) the mass fraction of the secondary, Delta the
relative position from the image fit. So a_photo = k * a_rel with k = beta - B, giving q.
"""

import sys

import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table

from centroid_response import centroid, operator

COLOUR = "--colour" in sys.argv
BETA_EFF = sys.argv[sys.argv.index("--beta-eff") + 1:sys.argv.index("--beta-eff") + 3] if "--beta-eff" in sys.argv else None
ea = pq.read_table(sys.argv[1]).to_pylist()
img = Table.read(sys.argv[2])[0]
tref = float(img["tref"])

windows = {}
if BETA_EFF:
    import lsf as L
    windows = {(x["tid"], x["strip"]): x for x in L.read_windows(BETA_EFF[0])}
matched = []
w, sw, th, pf, tau, cf = [], [], [], [], [], []
for r in ea:
    t = np.array(r["obs_time_tcb"][1:], float)  # AF only: SM AL errors are badly underestimated
    x = np.array([np.nan if v is None else v for v in r["centroid_pos_al"][1:]], float)
    e = np.array([np.nan if v is None else v for v in r["centroid_pos_error_al"][1:]], float)
    a = np.array([np.nan if v is None else v for v in r["scan_pos_angle"][1:]], float)
    u = np.array([bool(v) for v in r["used_by_agis_al"][1:]])
    ok = u & np.isfinite(x) & np.isfinite(e) & (e > 0) & (np.abs(x) < 1e5)
    if BETA_EFF:
        for j in np.flatnonzero(ok):
            window = windows.get((r["transit_id"], j + 1))
            if window is None:
                ok[j] = False
            else:
                matched.append(window)
    w += list(x[ok]); sw += list(e[ok]); th += list(np.deg2rad(a[ok])); pf += [r["parallax_factor_al"]] * ok.sum()
    cf += list(np.array([np.nan if v is None else v for v in r["colour_factor_al"][1:]], float)[ok])
    tau += list(2010.0 + t[ok] * 1e-9 / (365.25 * 86400) - tref)
w, sw, th, pf, tau, cf = map(np.array, (w, sw, th, pf, tau, cf))
cf = np.nan_to_num(cf)
s, c = np.sin(th), np.cos(th)


def fit(cols):
    A = np.column_stack(cols)
    mapping = operator(cols, sw)
    p = mapping @ w
    r = (w - A @ p) / sw
    chi2 = float(r @ r); dof = len(w) - A.shape[1]
    cov = (mapping * sw) @ (mapping * sw).T * chi2 / dof
    return p, np.sqrt(np.diag(cov)), chi2, dof, mapping


base = [s, c, pf, s * tau, c * tau]
extra = [cf] if COLOUR else []
p5, e5, c5, d5, _ = fit(base + extra)
p7, e7, c7, d7, map7 = fit(base + [0.5 * s * tau**2, 0.5 * c * tau**2] + extra)
p9, e9, c9, d9, _ = fit(base + [0.5 * s * tau**2, 0.5 * c * tau**2, s * tau**3 / 6, c * tau**3 / 6] + extra)
print(f"{len(w)} AF CCD observations; chi2/dof  5p {c5 / d5:.1f}   7p (acc) {c7 / d7:.1f}   9p (+jerk) {c9 / d9:.1f}")
if COLOUR:
    print(f"colour term (5p+C / 7p+C): dC = {p5[-1]:+.4f} ± {e5[-1]:.4f} / {p7[-1]:+.4f} ± {e7[-1]:.4f} um^-1")
print(f"parallax (7p) {p7[2]:.3f} ± {e7[2]:.3f} mas")
ap = p7[5:7]; eap = e7[5:7]
print(f"photocentre acceleration (7p, errors scaled to chi2/dof): ({ap[0]:.3f} ± {eap[0]:.3f}, {ap[1]:.3f} ± {eap[1]:.3f}) mas/yr²"
      f"  |a|={np.hypot(*ap):.3f}  PA={np.degrees(np.arctan2(*ap)) % 360:.1f}°")

D = np.array([img["dra*"], img["ddec"]])
if "acc_ra*" in img.colnames:
    arel = np.array([img["acc_ra*"], img["acc_dec"]])
    f = float(img["f"]); beta = f / (1 + f)
    if not np.isfinite(arel @ arel) or arel @ arel == 0:
        raise ValueError("undefined acceleration direction")
    cosang = ap @ arel / (np.hypot(*ap) * np.hypot(*arel))
    k = ap @ arel / (arel @ arel)
    if "es_acc_ra*" in img.colnames:
        earel = np.array([img["es_acc_ra*"], img["es_acc_dec"]])
    else:  # formal errors are ~5x too small (Sect. Uncertainties)
        earel = 5 * np.array([img["e_acc_ra*"], img["e_acc_dec"]])
    ek = np.sqrt(eap @ eap + k**2 * (earel @ earel)) / np.hypot(*arel)
    B = beta - k
    print(f"image: Delta=({D[0]:.1f},{D[1]:.1f}) mas, a_rel=({arel[0]:.2f},{arel[1]:.2f}) mas/yr², f={f:.2f} (beta={beta:.3f})")
    print(f"cos(a_photo, a_rel) = {cosang:+.3f};  k = a_photo/a_rel = {k:+.4f} ± {ek:.4f}  ->  B = beta - k = {B:.3f}"
          + (f"  ->  q = {B / (1 - B):.2f}" if 0 < B < 1 else "  (unphysical B)"))
    # main-sequence expectation: q ~ f^(1/4.5) in G (rough L ~ M^4.5)
    if BETA_EFF:
        L.match_fits("data/epoch_image")  # the pilot fits used v1
        lsfs = L.cached_lsfs(BETA_EFF[1])
        mu = np.array([img["mu_ra*"], img["mu_dec"]])
        separation = s * D[0] + c * D[1] + tau * (s * mu[0] + c * mu[1]) + 0.5 * tau**2 * (s * arel[0] + c * arel[1])
        shifts = np.array([centroid(L.get_lsf(lsfs, win), win["x"], v, f)
                           for win, v in zip(matched, separation, strict=True)])
        response = arel @ map7[5:7] / (arel @ arel)
        beff = response @ shifts
        print(f"matched-window raw slope = {separation @ shifts / (separation @ separation):.5f}")
        Be = beff - k
        print(f"beta_eff (centroid response of the blend) = {beff:.3f} (light fraction beta = {beta:.3f}) -> "
              f"B = {Be:.3f}" + (f" -> q = {Be / (1 - Be):.2f}" if 0 < Be < 1 else " (unphysical B)"))
    qms = f ** (1 / 4.5)
    print(f"main-sequence expectation q ~ f^(1/4.5) = {qms:.2f} -> B = {qms / (1 + qms):.3f}, k_expected = {beta - qms / (1 + qms):+.3f}")
