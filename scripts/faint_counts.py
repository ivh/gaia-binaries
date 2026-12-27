"""How many stars pass the target selection at fainter magnitudes: random sample of all_source_astrometry.

    uv run scripts/faint_counts.py fetch K N     # chunks k = K mod N of the sample (resumable)
    uv run scripts/faint_counts.py count         # same cuts as target_list.py, per magnitude

The amplitude reference (90th percentile of RUWE < 1.2 in |ecliptic latitude| and G) is rebuilt from the sample in 1-mag bins.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyvo

OUT = Path("data/faint_counts"); STEP, NCH, N_ALL = 100_000, 28, 2.79e9   # random_index_as < 2.8e6, about 0.1 %
ESA = "https://gea.esac.esa.int/tap-server/tap"


def fetch(k, n):
    for i in range(k, NCH, n):
        f = OUT / f"c{i:03d}.npz"
        for attempt in range(6):
            if f.exists():
                break
            t0 = time.time()
            try:
                t = pyvo.dal.TAPService(ESA).run_sync(
                    f"""SELECT raw_g_mean_mag AS g, ecl_lat, ruwe, ipd_frac_multi_peak AS mp, ipd_gof_harmonic_amplitude AS hamp, in_gaia_source
                    FROM gaiadr4.all_source_astrometry WHERE random_index_as >= {i * STEP} AND random_index_as < {(i + 1) * STEP}""", maxrec=200_000).to_table()
                np.savez(f, igs=np.array([str(v).strip().lower() in ("1", "true", "t") for v in t["in_gaia_source"]]),
                         **{c: np.ma.filled(t[c].astype(float), np.nan) for c in ("g", "ecl_lat", "ruwe", "mp", "hamp")})
                print(i, len(t), f"{time.time() - t0:.0f} s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(i, type(e).__name__, str(e)[:150], flush=True); time.sleep(5 * (attempt + 1))


def count():
    fs = sorted(OUT.glob("c*.npz")); d = [np.load(f) for f in fs]
    g, lat, ruwe, mp, h, igs = (np.concatenate([x[c] for x in d]) for c in ("g", "ecl_lat", "ruwe", "mp", "hamp", "igs"))
    scale = N_ALL / (len(fs) * STEP); beta = np.abs(lat); p90 = np.full(len(g), np.nan)
    B = [0, 10, 20, 30, 45, 60, 90.01]
    for lo in range(10, 21):
        for b0, b1 in zip(B[:-1], B[1:]):
            c = (g >= lo) & (g < lo + 1) & (beta >= b0) & (beta < b1); s = c & igs & (ruwe < 1.2) & np.isfinite(h)
            if s.sum() >= 30:
                p90[c] = np.percentile(h[s], 90)
    base = igs & (ruwe > 1.4) & (mp <= 2); sel = base & (h > p90)
    print(f"{len(g)} rows, scale {scale:.0f}\n  G      all   RUWE>1.4,mp<=2   selected  +-   share   (n in sample) [thousands]")
    for lo in range(10, 21):
        c = (g >= lo) & (g < lo + 1); n = sel[c].sum()
        print(f"{lo}-{lo + 1} {(c & igs).sum() * scale / 1e3:10.0f} {base[c].sum() * scale / 1e3:10.0f} {n * scale / 1e3:10.0f} {np.sqrt(n) * scale / 1e3:6.0f} {n / max((c & igs).sum(), 1):8.2%}  ({n})")


if __name__ == "__main__":
    count() if sys.argv[1] == "count" else fetch(int(sys.argv[2]), int(sys.argv[3]))
