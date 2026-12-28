import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fit_1d as F  # noqa: E402
from faint_orbit_test import expected_axis, pair_mass, projected_size  # noqa: E402
from lsf_1d import LSF1D, V2, rate  # noqa: E402
from lsf_v2_release import LSF2  # noqa: E402


def synthetic(lib, q, f, n_al=12, g=17.0, ntransit=40, seed=1):
    """Windows of a pair with linear motion q, with photon noise and a background of 200 e-."""
    rng = np.random.default_rng(seed); n = ntransit * 8; tr = np.repeat(np.arange(ntransit), 8)
    o = dict(src=np.ones(n, int), tid=tr, fov=1 + tr % 2, row=1 + tr % 7, strip=np.tile(np.arange(2, 10), ntransit), year=np.repeat(rng.uniform(2015, 2020, ntransit), 8), th=np.repeat(rng.uniform(0, 360, ntransit), 8),
             n=np.full(n, n_al), G=np.full(n, g), c=np.full(n, 1.0))
    o["row"][(o["row"] == 4)] = 5; t, th = o["year"] - F.TREF, np.deg2rad(o["th"]); w = (q[0] + q[2] * t) * np.sin(th) + (q[1] + q[3] * t) * np.cos(th); T = lib.profiles(o)
    X, P = np.full((n, 18), np.nan), np.full((n, 18), np.nan); x = (np.arange(n_al) - n_al / 2 + 0.5) * 58.9
    for i in range(n):
        u = x - rng.uniform(-30, 30) + w[i] * f / (1 + f); X[i, :n_al] = x; P[i, :n_al] = rng.poisson(rate(g) * (np.interp(u, lib.x, T[i]) + f * np.interp(u - w[i], lib.x, T[i])) / (1 + f) + 200)
    return o | dict(X=X, P=P)


def thiele_innes(a, i, w, O):
    ci = np.cos(np.radians(i)); cw, sw, cO, sO = (g(np.radians(x)) for x in (w, O) for g in (np.cos, np.sin))
    return np.array([a * (cw * cO - sw * sO * ci), a * (cw * sO + sw * cO * ci), a * (-sw * cO - cw * sO * ci), a * (-sw * sO + cw * cO * ci)])


class TestProjectedSize(unittest.TestCase):
    def test_mass_from_colour_magnitude_only(self):
        # At 10 pc G = M_G. The red dwarf and the first WD have the same absolute magnitude.
        g = np.array([12.7, 12.7, 10.1, 8.9, 11.3])
        mass, wd = pair_mass(g, 100., np.array([3., 0.4, -0.2, -0.5, 0.5]))
        np.testing.assert_array_equal(wd, [False, True, True, False, False])
        np.testing.assert_allclose(mass[~wd], 1.9 * 10**(-0.095 * (g[~wd] - 4.7)))
        np.testing.assert_allclose(expected_axis(mass[wd], 100., 365.25), 100 * 1.3**(1/3))

    def test_face_on_and_edge_on(self):
        # With periastron along the line of sight only the minor axis is visible.
        ti = np.stack([thiele_innes(0.7, inc, 90, 47) for inc in (0, 90, 180)])
        np.testing.assert_allclose(projected_size(20, 0.6, *ti.T), [32, 16, 32], atol=0.003)

    def test_sky_rotation_and_photocentre_scale(self):
        for inc in (25, 115):
            ti = thiele_innes(1, inc, 61, 0)
            E = np.linspace(0, 2*np.pi, 20000)
            x, y = np.cos(E) - 0.8, 0.6*np.sin(E)
            expected = 35*np.hypot(ti[0]*x + ti[2]*y, ti[1]*x + ti[3]*y).max()
            for a, node in [(0.01, 175), (-2.4, 23)]:
                self.assertAlmostEqual(projected_size(35, 0.8, *thiele_innes(a, inc, 61, node)), expected, delta=0.006)

    def test_missing_orientation(self):
        self.assertTrue(np.isnan(projected_size(35, 0.5, 0, 0, 0, 0)))


class TestReader1D(unittest.TestCase):
    def setUp(self):
        self.lib = LSF2(ROOT / "lsf/v2/gaia_dr4_empirical_lsf_v2_1d.fits"); self.arg = dict(fov=1, row=3, strip=5, gate=0, year=2017.0, charge=0.05, bp_rp=0.9)

    def test_needs_magnitude_and_window(self):
        self.assertRaises(ValueError, self.lib.profile, **self.arg)
        self.assertAlmostEqual(np.interp(np.arange(-530, 531, 58.9), self.lib.x, self.lib.profile(**self.arg, g=17.0, samples=12)).sum(), 1, delta=0.03)

    def test_frozen_calibration_base(self):
        base = LSF1D(V2)
        self.assertEqual(base.lib.meta["VARIANT"], "gvr")
        self.assertIsNone(base.colour)
        self.assertEqual(self.lib.meta["VARIANT"], "gvr+1d")

    def test_core_sharper_than_v2(self):
        """On average over the CCDs, in width (the peak also depends on the normalisation)."""
        new, old = LSF1D(), LSF1D(V2); fov, row, strip = (x.ravel() for x in np.meshgrid([1, 2], [1, 2, 3, 5, 6, 7], range(2, 10))); n = len(fov); x, k = new.x, np.abs(new.x) < 350
        o = dict(fov=fov, row=row, strip=strip, year=np.full(n, 2017.0), G=np.full(n, 17.0), c=np.full(n, 1.0), n=np.full(n, 12)); w = []
        for p, q in zip(new.profiles(o), old.profiles(o)):
            d = np.gradient(q, x); w.append(np.linalg.lstsq(np.stack([q, d, np.gradient(d, x) / 2, np.ones_like(q)], 1)[k], p[k], rcond=None)[0][2])
        self.assertTrue(-60 < np.mean(w) < -5)

    def test_many_windows_as_one(self):
        o = {k: np.array([v]) for k, v in dict(fov=2, row=6, strip=3, year=2018.3, G=15.2, c=2.8, n=18).items()}; a = LSF1D().profiles(o)[0]
        np.testing.assert_allclose(a, self.lib.profile(2, 6, 3, 0, 2018.3, rate(15.2) / 1e6, 2.8, g=15.2, samples=18), atol=1e-12)


class TestFit1D(unittest.TestCase):
    def test_recovers_a_pair_in_both_windows(self):
        lib = LSF1D(); true = [60.0, -45.0, 4.0, 3.0]
        for n, g in ((12, 17.0), (18, 14.5)):
            s = F.Star(synthetic(lib, true, 0.5, n, g), lib); r = F.row(s, "linear", F.fit(s, ("linear",))["linear"])
            np.testing.assert_allclose([r[k] for k in ("dra", "ddec", "mu_ra", "mu_dec")], true, atol=2.0); self.assertAlmostEqual(r["f"], 0.5, delta=0.05); self.assertLess(r["chi2"] / r["dof"], 1.15)

    def test_single_star_gains_nothing(self):
        lib = LSF1D(); s = F.Star(synthetic(lib, [0, 0, 0, 0], 0.0), lib); self.assertLess(F.row(s, "linear", F.fit(s, ("linear",))["linear"])["gain"], 0.1)

    def test_tables_are_continuous_and_agree_with_the_windows(self):
        lib = LSF1D(); s = F.Star(synthetic(lib, [80, 20, 0, 0], 0.3), lib); q = np.array([80.0, 20.0]); w, W = s.w("static", q), s.w("static", q, True)
        for f in np.unique(np.r_[F.FG[1:-1], (F.FG[1:] + F.FG[:-1]) / 2]):
            self.assertLess(abs(s.chi2(w, f + 1e-9).sum() - s.chi2(w, f - 1e-9).sum()), 1e-2)
        for f, tol in ((0.05, 0.01), (0.2, 0.01), (0.3, 0.01), (0.8, 0.01), (0.06, 0.1), (0.13, 0.1), (0.33, 0.1)):  # exact at the grid points, good enough for a start between them
            self.assertLess(abs(s.chi2(w, f).sum() / s.windows(W, f)[0] - 1), tol)

    def test_derivatives(self):
        lib = LSF1D(); s = F.Star(synthetic(lib, [80, 20, 0, 0], 0.3), lib); w, f = s.w("static", np.array([75.0, 25.0]), True), 0.33; c, r, jw, jf = s.windows(w, f)
        self.assertAlmostEqual(2 * (r * jf).sum() / ((s.windows(w, f + 1e-3)[0] - s.windows(w, f - 1e-3)[0]) / 2e-3), 1, delta=0.03)
        self.assertAlmostEqual(2 * (r * jw).sum() / ((s.windows(w + 0.2, f)[0] - s.windows(w - 0.2, f)[0]) / 0.4), 1, delta=0.03)

    def test_flux_ratios_off_the_grid(self):
        """Also between the grid points, where version 1 of the fits got stuck, and with honest errors."""
        lib = LSF1D(); pull = []
        for i, f in enumerate((0.06, 0.075, 0.09, 0.125, 0.17, 0.35, 0.45)):
            s = F.Star(synthetic(lib, [90.0, 40.0, 2.0, -3.0], f, g=16.0, seed=i), lib); r = F.row(s, "linear", F.fit(s, ("linear",))["linear"]); self.assertAlmostEqual(r["f"] / f, 1, delta=0.1)
            pull += [(r["f"] - f) / r["e_f"], (r["dra"] - 90) / r["e_dra"], (r["ddec"] - 40) / r["e_ddec"]]
        self.assertTrue(0.5 < np.std(pull) < 1.6, np.std(pull))

    def test_elements(self):
        """Every orientation: the elements give back the same orbit, not its mirror image."""
        for i in range(10, 180, 20):
            for w in range(5, 360, 30):
                for O in range(5, 360, 60):
                    q = np.r_[np.log(6.0), 0.0, 0.7, thiele_innes(90.0, i, w, O), 0]; e = F.elements(q); self.assertTrue(0 <= e["Omega"] < 180)
                    np.testing.assert_allclose(thiele_innes(e["a"], e["i"], e["omega"], e["Omega"]), q[3:7], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
