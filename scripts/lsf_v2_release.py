"""Reader for the v2 empirical LSF of Gaia DR4 AF windows (FITS, written by scripts/export_lsf_v2.py). Needs only numpy and astropy.

    from lsf_v2_release import LSF2, exposure
    lib = LSF2("gaia_dr4_empirical_lsf_v2_faint.fits")
    Q = rate * exposure(gate) / 1e6          # expected charge of the window [1e6 e-]; rate [e-/s] = median over windows of flux / exposure(gate)
    prof = lib.profile(fov=1, row=7, strip=2, gate=0, year=2016.4, charge=Q, bp_rp=0.9)     # on lib.x [mas]

The LSF of a window is the sum of BASE(fov, row, strip), GATE(gate group), CHARGE (terms in Q and Q^2, for ungated or gated windows), TIME (v1 year bin, and
the interval between the break dates per FoV), MU (AC position on the CCD, only in some variants) and COLOUR (linear term, nodes for red stars, and for BP-RP > 1.7 CCOL2 and
CCOL3 for each CCD: the two telescopes need nearly opposite corrections). The core broadens with Q. Do not compute Q from the
flux of the window itself: that rises when the image is sharper. For a variable star take the median rate of a visit, not of the whole mission.
Range of the calibration: 2-D windows, G 9-13 (Q 0.1-3; Q is clipped at 3), BP-RP 0.5-6.5, after OBMT revolution 1317, unflagged gates. Normalised so that the sum over samples spaced 58.9 mas is 1. Noise model as in v1: sigma^2 = p + (A p)^2 + (B F)^2 + SIGMA0^2.

Fainter stars have 1-D windows, 18 samples long at G 13-16 and 12 beyond. They need the file ..._v2_1d.fits (scripts/lsf_1d.py), which adds MAG18 and MAG12 (nodes in G for each length)
and CCOL1-3 (colour terms of each CCD: the two telescopes need nearly opposite corrections for red stars):
    prof = LSF2("gaia_dr4_empirical_lsf_v2_1d.fits").profile(fov=1, row=7, strip=2, gate=0, year=2016.4, charge=Q, bp_rp=0.9, g=17.5, samples=12)
Its range: G 13-19.5, ungated, BP-RP 0.5-5. Fit a free background in every window: it is not negligible there and was free in the calibration.
"""
import numpy as np
from astropy.io import fits

SAMPLE = 58.9  # mas
LINES = {0: 4500, 12: 2900, 11: 2048, 10: 1024, 9: 512, 8: 256, 7: 128, 6: 64, 5: 32, 4: 16, 3: 8, 2: 4, 1: 2}


def exposure(gate):
    """Exposure time [s] of a gate (0 = none), as used for the charge."""
    return LINES[int(gate) & 15] * 0.9828e-3


def ac_position(transit_id):
    """AC position on the CCD, -1 to 1, from the acquisition pixel in the transit identifier."""
    return ((int(transit_id) & 0xFFF) - 990) / 980


def colour_terms(c):
    """Factors of the parts CCOL1, CCOL2, CCOL3 (colour terms of each CCD; the files for 2-D windows have only the last two, for red stars)."""
    c = np.asarray(c, float); r = np.clip(c - 1.7, 0, 3.3); return np.where(np.isfinite(c), [np.clip(c, 0.4, 1.7) - 1, r, r * r], 0.0)


def gate_group(g):
    g = int(g)
    return "4" if 0 < g <= 5 else "7" if g in (6, 7) else str(g)


class LSF2:
    def __init__(self, path):
        with fits.open(path) as h:
            hd = h[0].header
            self.x = h["X"].data.astype(float)
            self.part = {(str(r["KIND"]).strip(), str(r["ID"]).strip()): r["PROFILE"].astype(float) for r in h["PARTS"].data}
            self.meta = {k: hd[k] for k in ("LIBRARY", "VERSION", "VARIANT", "CODE")}
            self.steps, self.nodes, self.year_edges = (h[k].data.astype(float) for k in ("STEPS", "NODES", "YEDGES"))
            self.mag = {n: h[f"MAG{n}"].data.astype(float) for n in (18, 12) if f"MAG{n}" in h}  # only in the file for 1-D windows
        self.A, self.B, self.sigma0 = hd["NOISE_A"], hd["NOISE_B"], hd["SIGMA0"]
        self.c0, self.cmin, self.cmax, self.clip, self.qmax = (hd[k] for k in ("COL_C0", "COL_MIN", "COL_MAX", "COL_CLIP", "QMAX"))

    def profile(self, fov, row, strip, gate, year, charge, bp_rp=np.nan, mu=0.0, g=None, samples=None):
        if self.mag and (g is None or samples not in self.mag):
            raise ValueError("1-D windows: give g and samples (18 or 12)")
        get = lambda kind, i: self.part.get((kind, str(i)), 0.0)
        q = min(charge, self.qmax)
        gated = "gated" if gate else "ungated"
        p = self.part[("base", f"{fov}{row}{strip}")] + get("gate", gate_group(gate)) + q * get("Q", gated) + q * q * get("Q2", gated)
        p = p + mu * get("mu", f"{fov}{row}{strip}") + mu * mu * get("mu2", f"{fov}{row}{strip}")
        p = p + get("year", int(np.digitize(year, self.year_edges))) + get("step", f"{fov}:{int(np.digitize(year, self.steps))}")
        if np.isfinite(bp_rp):
            p = p + (np.clip(bp_rp, self.cmin - self.clip, self.cmax + self.clip) - self.c0) * get("colour", "D")
            p = p + (np.clip(bp_rp, 0, self.nodes[0]) - 0.9) * get("colour", "L")
            for i in range(1, len(self.nodes)):
                a = np.interp(bp_rp, self.nodes, np.arange(len(self.nodes)) == i)
                if a:
                    p = p + a * get("red", i)
        if self.mag:
            p = p + sum(np.interp(g, self.mag[samples], e) * get(f"mag{samples}", i) for i, e in enumerate(np.eye(len(self.mag[samples]))))
        if ("ccol2", f"{fov}{row}{strip}") in self.part:
            p = p + sum(a * get(f"ccol{i + 1}", f"{fov}{row}{strip}") for i, a in enumerate(colour_terms(bp_rp)))
        # the terms were fitted with the flux of each window free, so their sum drifts (by 5 % for the reddest stars)
        return p * SAMPLE / ((self.x[1] - self.x[0]) * p.sum())

    def function(self, *args, **kw):
        p, x = self.profile(*args, **kw), self.x
        return lambda u: np.interp(u, x, p, left=0.0, right=0.0)

    def sigma(self, p, F):
        return np.sqrt(np.clip(p, 1, None) + (self.A * p) ** 2 + (self.B * F) ** 2 + self.sigma0 ** 2)
