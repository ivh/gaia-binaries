"""Reader for the released empirical DR4 LSF libraries (FITS, written by scripts/export_lsf.py). Needs only numpy
and astropy; no other code of this project.

    from lsf_release import LSFLibrary
    lib = LSFLibrary("gaia_dr4_empirical_lsf_bright.fits")
    prof = lib.profile(fov=1, row=7, strip=2, gate=7, year=2016.4, bp_rp=0.9)   # on lib.x [mas]
    L = lib.function(fov=1, row=7, strip=2, gate=7, year=2016.4, bp_rp=0.9)    # callable L(x), linear interpolation

The LSF of a window is base(fov, row, strip) + gate(gate group) + time(year bin) + (c - c0) D, with c = BP-RP clipped
to [cmin - 0.2, cmax + 0.2] and no colour term if BP-RP is unknown. Missing base keys fall back to the strip, then the
global LSF; missing corrections are zero. `gate` is the plain gate number (0 = none): for the DR4 column epoch_image.gates use
`gates & 15`, and avoid windows with any of the flag bits 4-7 set. Normalisation: the sum over a window sampled every 58.9 mas is about 1.
Noise model of a sample p in a window of flux F [e-]: sigma^2 = p + (A p)^2 + (B F)^2 + SIGMA0^2.
"""
import numpy as np
from astropy.io import fits


def gate_group(g):
    """Gate id -> correction group: gates 1-5 share group '4', gates 6-7 group '7', all others their own id."""
    g = int(g)
    if 0 < g <= 5:
        return "4"
    if g in (6, 7):
        return "7"
    return str(g)


class LSFLibrary:
    def __init__(self, path):
        with fits.open(path) as h:
            hd = h[0].header
            self.x = h["X"].data.astype(float)
            b, c = h["BASE"].data, h["CORR"].data
            self.meta = {k: hd[k] for k in hd if k not in ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "COMMENT", "")}
        self.A, self.B, self.sigma0 = hd["NOISE_A"], hd["NOISE_B"], hd["SIGMA0"]
        self.c0, self.cmin, self.cmax, self.clip = hd["COL_C0"], hd["COL_MIN"], hd["COL_MAX"], hd["COL_CLIP"]
        self.year_edges = [hd[f"YEDGE{i}"] for i in range(hd["NYEDGE"])]
        self.base = {}
        for r in b:
            k = str(r["KIND"]).strip()
            key = (int(r["FOV"]), int(r["ROW"]), int(r["STRIP"])) if k == "ccd" else (int(r["STRIP"]),) if k == "strip" else ()
            self.base[(k, key)] = r["PROFILE"].astype(float)
        self.corr = {(str(r["KIND"]).strip(), str(r["ID"]).strip()): r["PROFILE"].astype(float) for r in c}

    def year_bin(self, year):
        return int(np.digitize(year, self.year_edges))

    def profile(self, fov, row, strip, gate, year, bp_rp=np.nan):
        p = self.base.get(("ccd", (fov, row, strip)))
        if p is None:
            p = self.base.get(("strip", (strip,)), self.base[("global", ())])
        p = p.copy()
        for k in (("gate", gate_group(gate)), ("time", str(self.year_bin(year)))):
            if k in self.corr:
                p += self.corr[k]
        if np.isfinite(bp_rp) and ("colour", "D") in self.corr:
            c = np.clip(bp_rp, self.cmin - self.clip, self.cmax + self.clip)
            p += (c - self.c0) * self.corr[("colour", "D")]
        return p

    def function(self, *args, **kw):
        p, x = self.profile(*args, **kw), self.x
        return lambda u: np.interp(u, x, p, left=0.0, right=0.0)

    def sigma(self, p, F):
        return np.sqrt(np.clip(p, 1, None) + (self.A * p) ** 2 + (self.B * F) ** 2 + self.sigma0 ** 2)
