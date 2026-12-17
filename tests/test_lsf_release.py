import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lsf
from lsf_release import LSFLibrary

CACHES = [(ROOT / "data/epoch_image" / f"{t}_lsf.pkl", ROOT / f"lsf/gaia_dr4_empirical_lsf_{n}.fits")
          for t, n in (("templates_all", "bright"), ("templates_faint_all", "faint"))]


@unittest.skipUnless(all(p.exists() for pair in CACHES for p in pair), "needs the LSF caches of the validation archive")
class ReleasedLSF(unittest.TestCase):
    """the FITS libraries give the same LSF as the caches behind the published fits, for every gate id that occurs"""

    def test_all_gates(self):
        import pickle
        x = np.arange(-650, 650.5, 0.5)   # on the 0.5-mas grid of the FITS tables
        for cache, fits in CACHES:
            internal, released = pickle.loads(cache.read_bytes())["lsfs"], LSFLibrary(fits)
            for gate in (0, 4, 5, 7, 8, 9, 10, 11, 12, 16, 28, 32, 41, 42, 43, 44, 57, -121, -88, -55):
                for year, colour in ((2015.0, 0.3), (2017.0, 1.1), (2019.5, np.nan)):
                    w = dict(fov=1, row=3, strip=5, gate=gate, year=year, bp_rp=colour)
                    np.testing.assert_allclose(lsf.get_lsf(internal, w)(x), lsf.get_lsf(released, w)(x), atol=1e-12, err_msg=f"{fits.name} gate {gate}")


if __name__ == "__main__":
    unittest.main()
