"""Which component of a pair varies? Flux ratio per transit from the epoch images, folded on a known period.

    uv run scripts/variable_component.py IMAGES.parquet --freq 3.2391592 --t0 2468.74696 --phase0 0.274848 [--out TABLE.txt]

IMAGES: epoch images of one source, file name = source_id (on our server: html/images/<tile>/). Position and motion of the pair are
held at the catalogue values; per transit only f is fitted (window positions and fluxes profiled out). --freq [1/d], --t0 [d since
J2010.0] and --phase0 (phase of minimum) as in vari_eclipsing_binary (frequency, reference_time, derived_primary_ecl_phase).
f falls at minimum light if the fainter star varies and rises if the brighter one does. Two half-period harmonics are fitted, which
suits eclipsing binaries with similar minima. Times are not barycentred (up to 8 min, times cos of the ecliptic latitude).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
from paths import CATALOGUE, FITS  # noqa: E402

DF = 0.01
FGRID = np.arange(0, 1.5, DF)
F_SYS = 0.008  # per-transit scatter beyond the formal error
MIN_SEP = 60  # mas; closer projected pairs do not constrain f


def transit_chi2(ws, lib, c):
    """chi2 of one transit on FGRID with the pair geometry fixed, and the mean along-scan separation."""
    chi = np.zeros(len(FGRID))
    seps = []
    for w in ws:
        lsf = L.get_lsf(lib, w)
        th, tau = np.deg2rad(w["theta"]), w["year"] - c["tref"]
        sep = (c["dra"] + c["mu_ra"] * tau) * np.sin(th) + (c["ddec"] + c["mu_dec"] * tau) * np.cos(th)
        seps.append(sep)
        x, p, s = w["x"], np.nan_to_num(w["p"]), L.sig(w["p"], np.nansum(w["p"]))
        pk = L.peak(x, w["p"])
        x0 = np.arange(min(pk, pk - sep) - 40, max(pk, pk - sep) + 40, 1.0)
        a = np.array([lsf(x - v) for v in x0])
        b = np.array([lsf(x - v - sep) for v in x0])
        for k, f in enumerate(FGRID):
            m = (a + f * b) / (1 + f)
            flux = (m * p / s**2).sum(1) / (m * m / s**2).sum(1)
            cc = ((flux[:, None] * m - p) ** 2 / s**2).sum(1)
            j = cc.argmin()
            best = cc[j]
            if 0 < j < len(cc) - 1:
                curv = cc[j - 1] - 2 * cc[j] + cc[j + 1]
                if curv > 0:
                    best -= (cc[j + 1] - cc[j - 1]) ** 2 / (8 * curv)
            chi[k] += best
    return chi, np.mean(seps)


def fit_transit(ws, lib, c):
    chi, sep = transit_chi2(ws, lib, c)
    j = chi.argmin()
    f, e = FGRID[j], np.nan
    if 0 < j < len(FGRID) - 1:
        curv = chi[j - 1] - 2 * chi[j] + chi[j + 1]
        f, e = f - DF * (chi[j + 1] - chi[j - 1]) / (2 * curv), DF * np.sqrt(2 / curv)
    return (ws[0]["year"] - 2010) * 365.25, sep, f, e, chi[j] / (16 * len(ws)), len(ws)


def harmonics(phase, orders):
    return np.array([np.ones_like(phase)] + [g(2 * np.pi * k * phase) for k in orders for g in (np.cos, np.sin)]).T


def fit_curve(phase, f, s, orders=(2, 4)):
    X = harmonics(phase, orders)
    b = np.linalg.lstsq(X / s[:, None], f / s, rcond=None)[0]
    r = f - X @ b
    return b, r, float(np.sum((r / s) ** 2))


def main():
    L.match_fits(f"{FITS}/fits")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("--freq", type=float, required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--phase0", type=float, default=0.0)
    ap.add_argument("--catalogue", default=f"{CATALOGUE}/fullrun.parquet")
    ap.add_argument("--out", type=Path, help="write the per-transit table here")
    a = ap.parse_args()

    sid = int(a.images.stem)
    c = pq.read_table(a.catalogue, filters=[("source_id", "=", sid)]).to_pylist()[0]
    L._COLOURS = {sid: c["bp_rp"]}
    lib = L.cached_lsfs("data/epoch_image/templates_faint_all" if c["library"] == "faint" else "data/epoch_image/templates_all")
    transits = {}
    for w in L.read_windows(a.images, g=c["g"] if c.get("n_drop_gate") is not None else None):
        transits.setdefault(w["tid"], []).append(w)
    t, sep, f, e, rc, n = np.array([fit_transit(ws, lib, c) for ws in transits.values()]).T
    phase = ((t - a.t0) * a.freq - a.phase0) % 1
    use = np.isfinite(e) & (np.abs(sep) > MIN_SEP) & (rc < 1)
    ph, fu, s = phase[use], f[use], np.hypot(e[use], F_SYS)

    mean = np.average(fu, weights=1 / s**2)
    b, r, chi = fit_curve(ph, fu, s)
    grid = np.linspace(0, 0.5, 1001)
    curve = harmonics(grid, (2, 4)) @ b
    hi, lo = curve.max(), curve.min()
    print(f"{sid}: {len(t)} transits, {use.sum()} used")
    print(f"chi2: constant f {np.sum(((fu - mean) / s) ** 2):.1f}, half-period curve {chi:.1f}, "
          f"with odd harmonics {fit_curve(ph, fu, s, (1, 2, 3, 4))[2]:.1f}; rms {r.std():.4f}")
    print(f"f: max {hi:.3f}, min {lo:.3f} at orbital phase {grid[curve.argmin()]:.3f} (mod 0.5)")
    print(f"only fainter star varies:  {2.5 * np.log10(hi / lo):.2f} mag, blend {2.5 * np.log10((1 + hi) / (1 + lo)):.3f} mag")
    print(f"only brighter star varies: {2.5 * np.log10(hi / lo):.2f} mag, blend {2.5 * np.log10((1 + 1 / lo) / (1 + 1 / hi)):.3f} mag")
    for name, q in (("sep > 0", sep[use] > 0), ("sep < 0", sep[use] < 0)):
        print(f"{name}: {q.sum()} transits, mean residual {r[q].mean():+.4f}")
    freqs = np.random.default_rng(1).uniform(0.8 * a.freq, 1.25 * a.freq, 20000)
    trial = np.array([fit_curve((t[use] - a.t0) * v, fu, s)[2] for v in freqs])
    print(f"random frequencies with chi2 as low: {np.sum(trial <= chi)} of {len(freqs)}")
    if a.out:
        with a.out.open("w") as fh:
            fh.write(f"# {'t':>10s} {'phase':>6s} {'sep_al':>7s} {'f':>6s} {'e_f':>6s} {'n_ccd':>5s} used\n")
            for i in np.argsort(t):
                fh.write(f"{t[i]:12.4f} {phase[i]:6.3f} {sep[i]:7.1f} {f[i]:6.3f} {e[i]:6.3f} {int(n[i]):5d} {int(use[i]):4d}\n")


if __name__ == "__main__":
    main()
