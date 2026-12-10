"""Cache gaia_source astrometry (position, parallax, proper motion) for target lists, for the catalogue and the site.

    uv run scripts/fill_astrometry.py LIST.ecsv [LIST2.ecsv ...] [--chunk 50000] [--max-chunks N]

Writes/extends data/astrometry.parquet (one row per source_id; missing gaia_source rows stay NULL/NaN).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
from fill_colours import TAPS  # noqa: E402

CACHE = Path("data/astrometry.parquet")
COLS = ["ra", "dec", "parallax", "parallax_error", "pmra", "pmdec"]


def query(ids):
    import pyvo
    up = Table(dict(source_id=np.asarray(ids, dtype=np.int64)))
    q = ("SELECT u.source_id, " + ", ".join(f"g.{c}" for c in COLS) +
         " FROM tap_upload.ids AS u LEFT JOIN gaiadr4.gaia_source AS g ON g.source_id = u.source_id")
    for attempt in range(4):
        for url in TAPS:
            try:
                svc = pyvo.dal.TAPService(url)
                r = (svc.run_async if "esac" in url else svc.run_sync)(q, uploads={"ids": up}, maxrec=len(ids) + 10)
                return r.to_table()
            except Exception as e:  # noqa: BLE001
                print(f"  {url}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        time.sleep(60 * (attempt + 1))
    raise RuntimeError("both TAP services failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lists", nargs="+"); ap.add_argument("--chunk", type=int, default=50_000)
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    cache = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame({"source_id": np.array([], np.int64)})
    want = np.unique(np.concatenate([np.asarray(Table.read(f)["source_id"], np.int64) for f in a.lists]))
    todo = want[~np.isin(want, cache["source_id"].to_numpy())]
    print(f"{len(want)} sources, {len(todo)} not cached", flush=True)
    for k, lo in enumerate(range(0, len(todo), a.chunk)):
        if a.max_chunks and k >= a.max_chunks:
            break
        t0 = time.time()
        r = query(todo[lo:lo + a.chunk])
        new = pd.DataFrame({"source_id": np.asarray(r["source_id"], np.int64)})
        for c in COLS:
            new[c] = np.ma.filled(np.ma.asarray(r[c], dtype=float), np.nan)
        cache = pd.concat([cache, new]).drop_duplicates("source_id", keep="last").reset_index(drop=True)
        tmp = CACHE.with_suffix(".tmp.parquet")
        cache.to_parquet(tmp, index=False); tmp.replace(CACHE)
        print(f"chunk {k}: {len(new)} rows ({np.isnan(new['ra']).sum()} not in gaia_source, "
              f"{np.isnan(new['parallax']).sum()} without parallax) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
