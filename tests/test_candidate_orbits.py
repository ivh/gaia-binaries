import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import candidate_orbits as C
import fit_1d as F


class CandidateOrbits(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3); th = rng.uniform(0, 2 * np.pi, 80)
        self.s = SimpleNamespace(wS=np.sin(th), wC=np.cos(th), wt=rng.uniform(-2.9, 2.5, 80))
        self.x = np.array([np.log(30.0), 1.1, 0.7, 1.9, 0.4, 2.3, 0.2, 0.45])

    def free(self, x):
        return np.r_[np.log(x[5]), np.log(x[4] / (C.EMAX - x[4])), x[6], C.thiele_innes(np.exp(x[0]), *x[1:4]), x[7]]

    def test_both_parametrisations_give_the_same_track(self):
        np.testing.assert_allclose(C.by_elements(self.x, self.s), C.by_thiele_innes(self.free(self.x), self.s), atol=1e-9)

    def test_elements_survive_the_round_trip(self):
        e = F.elements(np.r_[self.free(self.x)[:7], 0]); np.testing.assert_allclose([e["a"], e["i"], e["omega"], e["Omega"]], [30, *np.degrees([1.9, 1.1, 0.7])], rtol=1e-9)

    def test_fit_recovers_an_orbit_and_the_prior_counts(self):
        s, true = self.s, C.by_elements(self.x, self.s)

        def windows(w, f):  # a linear stand-in for the images: separation and light fraction measured to 1 mas and 0.01
            b = f / (1 + f); r = np.c_[w - true, np.full(80, (b - 0.45) / 0.01 / np.sqrt(80))]; z = np.zeros(80)
            return (r**2).sum(), r, np.c_[np.ones(80), z], np.c_[z, np.full(80, 1 / 0.01 / np.sqrt(80) / (1 + f) ** 2)]
        s.windows = windows; start = self.x + np.r_[0.1, 0.1, -0.1, 0.1, 0.05, 0.05, 0.05, 0.1]; r = C.fit(s, C.by_elements, start, C.STEP)
        np.testing.assert_allclose(r["x"], self.x, atol=1e-3); W = np.zeros((8, 8)); W[5, 5] = 1e12; q = C.fit(s, C.by_elements, start, C.STEP, prior=(start, W)); self.assertAlmostEqual(q["x"][5], start[5], places=5)

    def test_image_mass_and_its_error(self):
        x = self.free(self.x); V = np.diag([1e-4, 0, 0, 0, 0, 0, 0, 0.0]); m, e = C.image_mass(x, V, 10.0, 0.1); self.assertAlmostEqual(m, 3**3 / 2.3**2, places=6); self.assertAlmostEqual(e / m, np.hypot(0.02, 0.03), places=6)
        a = np.zeros(8); a[0], a[3:7] = 2 / 3, x[3:7]; self.assertLess(C.image_mass(x, 1e-4 * np.outer(a, a), 10.0, 0.0)[1] / m, 0.021)  # a rising with P by Kepler's law leaves 3 * 1 % - 2 * 0.67 %

    def test_parallax_factor_is_bounded_and_yearly(self):
        t = np.linspace(-2, 2, 9); p = C.parallax_factor(80.0, -40.0, t, np.ones(9), np.zeros(9)); self.assertLess(np.abs(p).max(), 1.05); np.testing.assert_allclose(p[::2], p[0], atol=0.05)


if __name__ == "__main__":
    unittest.main()
