"""All DR4 LPVs with G_model < 14 (targets have G < 13) -> data/xmatch/lpv.parquet.
Chunked in source_id because anonymous async results stop at 50000 rows."""
import numpy as np
import pandas as pd
from astroquery.gaia import Gaia

Gaia.ROW_LIMIT = -1
COLS = """source_id, score_lpv, chemical_type, model_phot_frequency, model_g_mean_mag, model_g_amplitude,
       model_rp_amplitude, model_bp_amplitude, median_delta_wl_rp"""


def get(lo, hi):
    t = Gaia.launch_job_async(f"""SELECT {COLS} FROM gaiadr4.vari_long_period_variable
        WHERE model_g_mean_mag < 14 AND source_id >= {lo} AND source_id < {hi}""", verbose=False).get_results()
    if len(t) >= 50000:
        mid = (lo + hi) // 2
        return get(lo, mid) + get(mid, hi)
    print(lo, hi, len(t), flush=True)
    return [t.to_pandas()]


edges = np.linspace(0, 6_917_528_997_577_384_320, 25).astype(np.int64)
parts = sum((get(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])), [])
d = pd.concat(parts, ignore_index=True)
d.columns = [c.lower() for c in d.columns]
d.to_parquet("data/xmatch/lpv.parquet")
print(len(d))
