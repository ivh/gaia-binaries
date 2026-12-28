import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_errors import formal_errors


class FormalErrors(unittest.TestCase):
    def test_curvature(self):
        for n in (5, 7):
            q = np.arange(1., n + 1)

            def evaluate(A):
                def loss(x):
                    return (x - q) @ A @ (x - q)
                return np.hstack(formal_errors(loss, q, 4, 1))

            good = np.eye(n)
            np.testing.assert_allclose(evaluate(good), [2.] * (n + 1) + [np.degrees(2 / np.sqrt(5))])
            saddle = good.copy()
            saddle[:3, :3] = 3 * np.eye(3) - 2
            self.assertTrue((np.diag(np.linalg.inv(saddle)) > 0).all())
            for bad in (saddle, np.zeros_like(good), np.full_like(good, np.nan)):
                self.assertTrue(np.isnan(evaluate(bad)).all())
