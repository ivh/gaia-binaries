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
        bad = [dict(ruwe=1.3), dict(mp=3), dict(nss_type="SB1"), dict(bp_rp=2.7), dict(warn="lpv"), dict(bad_frac=0.1), dict(status="failed"), dict(g=5.5)]
        c = pd.concat([stars(1, 0.1), stars(1, 0.1, bp_rp=np.nan)] + [stars(1, 0.1, **b) for b in bad], ignore_index=True)
        self.assertEqual(Q.low_ruwe_mask(c).tolist(), [True, True] + [False] * len(bad))

    def test_low_ruwe_nulls_count_only_beyond_60_mas(self):
        import tempfile
        cat = pd.concat([self.cat, self.cat.assign(rho=45.0)], ignore_index=True)
        nss = Q.null_mask(cat)
        maps, alone = Q.catalogue_maps(cat, pd.concat([stars(300, 0.1), stars(300, 0.1, rho=45.0)]), nss, nss)
        with tempfile.TemporaryDirectory() as d:
            Q.save(maps, Path(d) / "q.npz", 1.0, alone)
            q, q_nss = (Q.qvalues(Q.load(Path(d) / "q.npz", k), [12.0] * 2, [100.0, 45.0], [0.1] * 2, [5.0] * 2) for k in ("q", "nss"))
        self.assertLess(q[0], q_nss[0])
        self.assertEqual(q[1], q_nss[1])


class TooBright(unittest.TestCase):
    def test_not_in_the_map(self):
        cat = pd.concat([stars(50, 5.0, g=5.7), stars(50, 0.1, g=5.7, nss_type="Orbital", nss_rmax=1.0)], ignore_index=True)
        more = pd.concat([cat, stars(500, 5.0, g=5.5)], ignore_index=True)
        with np.errstate(all="ignore"):
            a, b = (Q.make(c)["bright"] for c in (cat, more))
        np.testing.assert_array_equal(a, b)


class Companions(unittest.TestCase):
    def fit(self, ra, gain=1.0, t=2017.5, f=0.05):
        return pd.DataFrame(dict(ra=[ra], dec=[0.0], mra=[2.0], mdec=[0.0], f=[f], t=[t], gain=[gain]))

    def test_confirmed(self):
        import null_companions as C
        full, a, b = self.fit(100.0), self.fit(97.0, t=2016.0), self.fit(103.0, t=2019.0)
        self.assertTrue(C.confirmed(full, a, b)[0])
        self.assertFalse(C.confirmed(full, a, self.fit(130.0, t=2019.0))[0])
        self.assertFalse(C.confirmed(full, a, self.fit(103.0, t=2019.0, gain=0.4))[0])
        self.assertFalse(C.confirmed(full, a, self.fit(103.0, t=2019.0, f=0.2))[0])


if __name__ == "__main__":
    unittest.main()
