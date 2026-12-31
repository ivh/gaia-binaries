"""Which star of a pair eclipses? Flux ratio per transit against the prediction from Gaia's light curve model of the blend.

    uv run scripts/variable_eclipses.py [--fig SOURCE_ID]

Reads data/variable_component/eclipsing_gaia.csv (rows of vari_eclipsing_binary) and the scans of variable_scan.py. For each star
two predictions with one free parameter (f at maximum light) are fitted: only the fainter or only the brighter star varies.
Writes data/variable_component/eclipses.csv; --fig also draws paper/figs/variable_component.pdf.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/variable_component")
F_SYS, MIN_SEP = 0.008, 60  # per-transit scatter beyond the formal error; least useful separation along scan [mas]
SCALE = np.linspace(0.6, 1.6, 1001)


def flux_ratios(sid):
    """t, f, sigma of the usable transits; same cuts as variable_component.py."""
    z = np.load(D / f"check/scan_v2/{sid}.npz")
    chi, g, n, k = z["chi2"], z["fgrid"], z["n"], np.arange(len(z["t"]))
    j = chi.argmin(1)
    i = np.clip(j, 1, len(g) - 2)
    curv = chi[k, i - 1] - 2 * chi[k, i] + chi[k, i + 1]
    step = g[1] - g[0]
    use = (i == j) & (curv > 0) & (np.abs(z["sep"]) > MIN_SEP) & (chi[k, j] / (16 * n) < 1)
    i, k, curv = i[use], k[use], curv[use]
    f = g[i] - step * (chi[k, i + 1] - chi[k, i - 1]) / (2 * curv)
    return z["t"][use], f, np.hypot(step * np.sqrt(2 / curv), F_SYS)


def blend(c, phase):
    """Dimming [mag] of the blend below its maximum in Gaia's geometric model; phase as in the DR4 table."""
    def val(name):
        v = getattr(c, name, np.nan)
        return 0.0 if pd.isna(v) else v

    def m(p):
        y = np.zeros_like(p)
        for k in (1, 2):
            if val(f"geom_model_gaussian{k}_sigma") > 0:
                x = (p - val(f"geom_model_gaussian{k}_phase") + 0.5) % 1 - 0.5
                y += val(f"geom_model_gaussian{k}_depth") * np.exp(-0.5 * (x / val(f"geom_model_gaussian{k}_sigma")) ** 2)
        return y + val("geom_model_cosine_half_period_amplitude") * np.cos(4 * np.pi * (p - val("geom_model_cosine_half_period_phase")))
    return m(phase) - m(np.linspace(0, 1, 5001)).min()


def predict(dm, fmax):
    """f if only the fainter, or only the brighter star varies. NaN where that star does not have enough light to lose."""
    lost = (1 + fmax) * (1 - 10 ** (-0.4 * dm))  # in units of the brighter star's flux at maximum
    return np.where(lost < fmax, fmax - lost, np.nan), np.where(lost < 1, fmax / np.where(lost < 1, 1 - lost, 1), np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fig", type=int)
    a = ap.parse_args()
    rows = []
    for c in pd.read_csv(D / "eclipsing_gaia.csv").itertuples():
        t, f, s = flux_ratios(c.source_id)
        phase = ((t - c.reference_time) * c.frequency) % 1
        dm = blend(c, phase)
        f0 = np.average(f, weights=1 / s**2)
        best = []
        for k in (0, 1):
            # where the star has too little light for the observed dimming, f = 0 (fainter) is the closest it can get
            chi = [np.sum(((np.nan_to_num(predict(dm, v * f0)[k], nan=0.0 if k == 0 else 1e3) - f) / s) ** 2) for v in SCALE]
            best.append((min(chi), f0 * SCALE[int(np.argmin(chi))]))
        d = np.abs((phase - c.derived_primary_ecl_phase + 0.5) % 1 - 0.5)
        w = 1 / s**2
        ecl, out = dm > 0.5 * c.derived_primary_ecl_depth, dm < 0.1 * c.derived_primary_ecl_depth
        ecl &= d < 0.25
        rows.append(dict(source_id=c.source_id, period=1 / c.frequency, depth=c.derived_primary_ecl_depth, model=c.model_type, n=len(f),
                         n_ecl=ecl.sum(), f_out=np.average(f[out], weights=w[out]), f_ecl=np.average(f[ecl], weights=w[ecl]) if ecl.any() else np.nan,
                         chi2_const=np.sum(((f - f0) / s) ** 2), chi2_faint=best[0][0], chi2_bright=best[1][0], fmax_faint=best[0][1], fmax_bright=best[1][1],
                         g_faint_depth_possible=float(c.derived_primary_ecl_depth < 2.5 * np.log10(1 + f0))))
        if a.fig == c.source_id:
            figure(c, phase, f, s, best)
    r = pd.DataFrame(rows)
    r.to_csv(D / "eclipses.csv", index=False)
    print(r.round(3).T.to_string())


def figure(c, phase, f, s, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
    p0 = c.derived_primary_ecl_phase
    x = np.linspace(-0.25, 1.25, 1501)
    dm = blend(c, (x + p0) % 1)
    ph = (phase - p0) % 1
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.46, 3.6), sharex=True, height_ratios=(1, 2.2), layout="constrained")
    a.plot(x, dm, "k-", lw=1.2)
    a.invert_yaxis()
    a.set_ylabel("Dimming of\nboth stars [mag]")
    b.plot(x, predict(dm, best[0][1])[0], "-", c="#0072B2", lw=1.5, label="predicted, fainter star varies")
    b.plot(x, predict(dm, best[1][1])[1], "--", c="#D55E00", lw=1.5, label="predicted, brighter star varies")
    for k in (-1, 0, 1):
        q = (ph + k > -0.25) & (ph + k < 1.25)
        b.errorbar(ph[q] + k, f[q], s[q], fmt="o", ms=2.5, lw=0.7, c="k" if k == 0 else "0.6", label="epoch images" if k == 0 else None)
    b.set_xlim(-0.25, 1.25)
    b.set_ylim(0.10, 0.37)
    b.set_xlabel(f"Orbital phase ($P={24 / c.frequency:.2f}$ h)")
    b.set_ylabel("Flux ratio $f$")
    b.legend(loc="upper center", frameon=False)
    fig.savefig("paper/figs/variable_component.pdf")


if __name__ == "__main__":
    main()
