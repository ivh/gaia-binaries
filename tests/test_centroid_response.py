import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from centroid_response import operator, orbit_response


class CentroidResponse(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.t = np.sort(rng.uniform(-2, 3, 80))
        self.theta = rng.uniform(0, 2 * np.pi, len(self.t))
        self.s, self.c = np.sin(self.theta), np.cos(self.theta)
        self.pf = np.sin(2 * np.pi * self.t + self.theta)
        self.base = [self.s, self.c, self.pf, self.t * self.s, self.t * self.c]

    def test_acceleration_with_colour_and_weights(self):
        a = np.array([3., -2.])
        colour = np.cos(self.t)
        cols = self.base + [0.5 * self.t**2 * v for v in (self.s, self.c)] + [colour]
        sigma = np.linspace(.1, 2., len(self.t))
        response = a @ operator(cols, sigma)[5:7] / (a @ a)
        sep = np.column_stack(cols) @ np.array([100, 25, 0, 4, 2, *a, 0])
        shift = .2 * sep + 4 * colour - 2 * self.pf + 50 * self.s
        self.assertAlmostEqual(response @ shift, .2)
        shift += np.sin(self.t)
        fit = np.linalg.lstsq(np.column_stack(cols) / sigma[:, None], shift / sigma, rcond=None)[0]
        self.assertAlmostEqual(response @ shift, a @ fit[5:7] / (a @ a))

    def test_fixed_orbit(self):
        sep = self.s * np.cos(self.t) + self.c * np.sin(self.t)
        shift = -.04 * sep + np.column_stack(self.base) @ np.arange(1., 6.)
        self.assertAlmostEqual(orbit_response(self.theta, self.t, self.pf, sep, shift), -.04)
        with self.assertRaises(ValueError):
            orbit_response(self.theta, self.t, self.pf, self.pf, shift)
