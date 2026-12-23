"""Flux ratio against orbital phase for 2241904934885637760, with the predictions from Gaia's blended light curve.

    uv run scripts/fig_variable_component.py    (needs the table written by variable_component.py --out)
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = "data/variable_component/2241904934885637760"
# vari_eclipsing_binary: geom_model_* (two Gaussians and a cosine at half the period), G mag
PH1, S1, D1 = 0.274848, 0.053035, 0.060100
PH2, S2, D2 = 0.773738, 0.053445, 0.054542
ACOS = 0.020624

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})


def blend(phase):
    """Dimming of the blend [mag] below its maximum; phase 0 = primary minimum."""
    def m(p):
        d = lambda c: (p + PH1 - c + 0.5) % 1 - 0.5  # noqa: E731
        return D1 * np.exp(-0.5 * (d(PH1) / S1) ** 2) + D2 * np.exp(-0.5 * (d(PH2) / S2) ** 2) + ACOS * np.cos(4 * np.pi * p)
    return m(phase) - m(np.linspace(0, 1, 2001)).min()


def predict(phase, fmax):
    lost = (1 + fmax) * (1 - 10 ** (-0.4 * blend(phase)))  # in units of the NW star's flux at maximum
    return fmax - lost, fmax / (1 - lost)


t, ph, sep, f, e, n, used = np.loadtxt(f"{D}_transits.txt").T
u = used == 1
ph, f, e = ph[u], f[u], np.hypot(e[u], 0.008)
grid = np.linspace(0.6, 1.2, 601)
chi = np.array([[np.sum(((p - f) / e) ** 2) for p in predict(ph, v)] for v in grid * 0.264])
fse, fnw = 0.264 * grid[chi.argmin(axis=0)]
print(f"free f at maximum only: SE varies f = {fse:.3f}, chi2 {chi[:, 0].min():.0f}; NW varies f = {fnw:.3f}, chi2 {chi[:, 1].min():.0f}; {u.sum()} transits")

x = np.linspace(-0.25, 1.25, 1501)
fig, (a, b) = plt.subplots(2, 1, figsize=(3.46, 3.9), sharex=True, height_ratios=(1, 2.2), layout="constrained")
a.plot(x, blend(x), "k-", lw=1.2)
a.invert_yaxis()
a.set_ylabel("Blend dimming\n[G mag]")
a.set_title("Gaia light curve model, both stars together", fontsize=8)
b.plot(x, predict(x, fse)[0], "-", c="#0072B2", lw=1.5, label="predicted, SE star varies")
b.plot(x, predict(x, fnw)[1], "--", c="#D55E00", lw=1.5, label="predicted, NW star varies")
for k in (-1, 0, 1):
    q = (ph + k > -0.25) & (ph + k < 1.25)
    c = "k" if k == 0 else "0.6"
    b.errorbar(ph[q] + k, f[q], e[q], fmt="o", ms=2.5, lw=0.7, c=c, label="epoch images" if k == 0 else None)
b.set_xlim(-0.25, 1.25)
b.set_ylim(0.10, 0.37)
b.set_xlabel("Orbital phase (P = 7.41 h)")
b.set_ylabel("Flux ratio SE / NW")
b.legend(loc="upper center", ncols=1, frameon=False)
for ext in ("png", "pdf"):
    fig.savefig(f"{D}_phase.{ext}", dpi=300)
