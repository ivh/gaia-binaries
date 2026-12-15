"""Centroid response beta_eff for the NSS-orbit test pairs (scripts/nss_orbit_fit.py): the fitted centroid of a partly
resolved blend follows the companion less than the light centroid beta = f/(1+f) does, so B = beta_eff - k, not
beta - k (Sect. disc_photo; the pilot's version is photocentre.py --beta-eff).

    uv run scripts/nss_beta_eff.py [-j 32]

For every pair of data/epoch_image/nss_orbit_test/summary.ecsv: companion on s x (NSS photocentre orbit) at each
window's epoch, blend = (L(x) + f L(x - w)) / (1 + f) with the window's LSF, single-star LSF fit -> centroid shift c;
beta_eff = sum(c w) / sum(w^2). Writes beta_eff.ecsv next to the summary (read by nss_orbit_summary.py).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from site_plots import LIBRARIES  # noqa: E402

D = Path("data/epoch_image/nss_orbit_test")
T0REF = 2017.5  # NSS t_periastron counts from J2017.5 (nss_orbit_fit.py)


def thiele_innes(o):
    TI = np.array([o.a_thiele_innes, o.b_thiele_innes, o.f_thiele_innes, o.g_thiele_innes], float)
    if not np.all(np.isfinite(TI)):  # 'Orbital' solutions: Campbell elements only
        w_, O_, i_ = np.radians([o.arg_periastron, o.pos_ascending_node, o.inclination]); a0 = float(o.semi_major_axis)
        TI = a0 * np.array([np.cos(w_) * np.cos(O_) - np.sin(w_) * np.sin(O_) * np.cos(i_),
                            np.cos(w_) * np.sin(O_) + np.sin(w_) * np.cos(O_) * np.cos(i_),
                            -np.sin(w_) * np.cos(O_) - np.cos(w_) * np.sin(O_) * np.cos(i_),
                            -np.sin(w_) * np.sin(O_) + np.cos(w_) * np.cos(O_) * np.cos(i_)])
    return TI


def track(P, e, T0, ti, t):
    M = 2 * np.pi * (t - T0) / P
    E = M.copy()
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    X, Y = np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E)
    A, B, F, G = ti
    return B * X + G * Y, A * X + F * Y   # dra*, ddec


def one(args):
    sid, img, g, s, f, P, e, T0, ti = args
    lsfs = L.cached_lsfs(next(lib for gmax, lib in LIBRARIES if g < gmax))
    num = den = 0.0
    for w_ in L.read_windows(str(img)):
        dra, dde = track(P, e, T0, s * ti, np.array([w_["year"]]))
        th = np.radians(w_["theta"])
        wsep = float(dra[0] * np.sin(th) + dde[0] * np.cos(th))
        l_ = L.get_lsf(lsfs, w_); x_ = w_["x"]
        prof = (l_(x_) + f * l_(x_ - wsep)) / (1 + f)
        c = least_squares(lambda u: u[1] * l_(x_ - u[0]) - prof, [f / (1 + f) * wsep, 1.0]).x[0]
        num += c * wsep; den += wsep * wsep
    return sid, f / (1 + f), num / den


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("-j", type=int, default=32)
    a = ap.parse_args()
    summ = Table.read(D / "summary.ecsv").to_pandas()
    cat = pd.read_parquet("data/catalogue/fullrun.parquet", columns=["source_id", "tile", "g"]).set_index("source_id")
    o = pd.read_parquet("data/xmatch/nss_orbit.parquet")
    o = o[o.solution_type.isin(["Orbital", "AstroSpectroSB1", "OrbitalAlternative"])]
    o = o.sort_values("significance", ascending=False).drop_duplicates("source_id").set_index("source_id")
    jobs = []
    for r in summ.itertuples():
        c, n = cat.loc[r.source_id], o.loc[r.source_id]
        img = Path("data/fullrun/images") / str(c.tile) / f"{r.source_id}.parquet"
        jobs.append((int(r.source_id), img, float(c.g), float(r.s), float(r.f), n.period / 365.25,
                     float(n.eccentricity), T0REF + n.t_periastron / 365.25, thiele_innes(n)))
    with ProcessPoolExecutor(a.j) as ex:
        res = list(ex.map(one, jobs))
    t = Table(rows=res, names=["source_id", "beta", "beta_eff"])
    t.write(D / "beta_eff.ecsv", overwrite=True)
    r = t["beta_eff"] / t["beta"]
    print(f"{len(t)} pairs; beta_eff / beta median {np.median(r):.3f} (10-90 % {np.percentile(r, 10):.3f}-{np.percentile(r, 90):.3f})")


if __name__ == "__main__":
    main()
