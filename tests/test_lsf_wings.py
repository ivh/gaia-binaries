import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lsf as L
from lsf_release import LSFLibrary


class WingFit(unittest.TestCase):
    def setUp(self):
        # The outermost left basis has no support in a local CCD fit.
        x = np.arange(-599.5, 600, 0.5)
        y = 0.4 * np.exp(-0.5 * (x / 48)**2) + 0.003
        self.global_profile = L.LSF(L.fit_spline(x, y, np.ones_like(x)))
        self.x = x[x >= -482]
        self.y = self.global_profile(self.x)
        self.w = np.ones_like(self.x)

    def test_missing_and_nearly_empty_basis(self):
        for edge in (-482., -500.001):
            with self.assertRaisesRegex(ValueError, "ill-conditioned"):
                L.fit_spline(np.r_[edge, self.x], np.r_[0.003, self.y], np.r_[1., self.w])

    def test_fill_wing_but_keep_local_core(self):
        y = self.y + 0.01 * np.exp(-0.5 * (self.x / 48)**2)
        base = L.LSF(L.fit_spline(self.x, y, self.w, prior=self.global_profile))
        delta = L.LSF(L.fit_spline(self.x, y - self.y, self.w, prior=np.zeros_like))
        self.assertAlmostEqual(base(0) - self.global_profile(0), 0.01, places=5)
        self.assertAlmostEqual(delta(0), 0.01, places=5)
        u = np.arange(-600, -482, 0.5)
        np.testing.assert_allclose(base(u), self.global_profile(u), atol=1e-6)
        np.testing.assert_allclose(delta(u), 0, atol=1e-6)

    def test_wing_penalty_cannot_repair_missing_core(self):
        m = np.abs(self.x) > 160
        with self.assertRaises(ValueError):
            L.fit_spline(self.x[m], self.y[m], self.w[m], prior=self.global_profile)

    def test_grid_margin(self):
        for sign in (-1, 1):
            values = self.global_profile(sign * np.arange(600, 651, 0.5))
            self.assertGreater(values[0], 0)
            self.assertTrue(np.all(np.diff(values) <= 0))
            self.assertEqual(values[-1], 0)


class ReleasedWings(unittest.TestCase):
    def test_full_profiles(self):
        for name in ("bright", "faint"):
            lib = LSFLibrary(ROOT / "lsf" / f"gaia_dr4_empirical_lsf_{name}.fits")
            self.assertEqual(lib.meta["STAMP"].split()[0], L.CACHE_VERSION)
            # Bound all CCD, gate, time and colour combinations, including
            # missing corrections. The extrema of the colour term are at the ends.
            base = np.array(list(lib.base.values()))
            terms = [[v for (k, _), v in lib.corr.items() if k == kind] for kind in ("gate", "time")]
            terms.append([(c - lib.c0) * lib.corr["colour", "D"]
                          for c in (lib.cmin - lib.clip, lib.cmax + lib.clip)])
            for op in (np.min, np.max):
                edge = op(base, axis=0)
                for term in terms:
                    edge += op([np.zeros_like(edge), *term], axis=0)
                self.assertTrue(np.all(np.isfinite(edge)))
                self.assertLess(np.max(np.abs(edge[np.abs(lib.x) > 470])), 0.01)
                np.testing.assert_array_equal(edge[[0, -1]], 0)


if __name__ == "__main__":
    unittest.main()
