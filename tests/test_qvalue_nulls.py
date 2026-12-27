import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qvalue as Q


def stars(n, d, **kw):
    return pd.DataFrame(dict(g=12.0, rho=100.0, f=0.1, dchi2_win=np.full(n, d), status="ok", nss_type=None, nss_rmax=np.nan, warn="",
                             bad_frac=0.0, ruwe=1.0, mp=0, bp_rp=1.0) | kw)


class ExtraNulls(unittest.TestCase):
    def setUp(self):
        self.cat = pd.concat([stars(100, 5.0), stars(100, 0.1, nss_type="Orbital", nss_rmax=1.0)], ignore_index=True)

    def q(self, extra):
        maps = {k: (v, Q.G_EDGES[k]) for k, v in Q.make(self.cat, extra=extra).items()}
        return Q.qvalues(maps, [12.0], [100.0], [0.1], [5.0])[0]

    def test_extra_nulls_count_as_nulls_only(self):
        base = self.q(None)
        self.assertLess(self.q(stars(300, 0.1)), base)
        self.assertGreater(self.q(stars(300, 5.0)), base)

    def test_low_ruwe_mask(self):
        bad = [dict(ruwe=1.3), dict(mp=3), dict(nss_type="SB1"), dict(bp_rp=2.7), dict(warn="lpv"), dict(bad_frac=0.1), dict(status="failed")]
        c = pd.concat([stars(1, 0.1), stars(1, 0.1, bp_rp=np.nan)] + [stars(1, 0.1, **b) for b in bad], ignore_index=True)
        self.assertEqual(Q.low_ruwe_mask(c).tolist(), [True, True] + [False] * len(bad))


if __name__ == "__main__":
    unittest.main()
