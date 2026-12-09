"""Pre-fill data/colours.ecsv (BP-RP for the LSF colour term) for whole target lists in bulk, so that the
fit workers never query TAP one source at a time.

    uv run scripts/fill_colours.py LIST.ecsv [LIST2.ecsv ...] [--chunk 50000] [--max-chunks N]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyvo
from astropy.table import Table, unique, vstack

sys.path.insert(0, str(Path(__file__).parent))
from lsf import COLOUR_CACHE  # noqa: E402

TAPS = ["https://gea.esac.esa.int/tap-server/tap", "https://gaia.ari.uni-heidelberg.de/tap"]


def query(ids):
    up = Table(dict(source_id=np.asarray(ids, dtype=np.int64)))
    q = "SELECT u.source_id, g.bp_rp FROM tap_upload.ids AS u LEFT JOIN gaiadr4.gaia_source AS g ON g.source_id = u.source_id"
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
    cache = Table.read(COLOUR_CACHE) if COLOUR_CACHE.exists() else Table(dict(source_id=np.array([], np.int64), bp_rp=np.array([])))
    want = np.unique(np.concatenate([np.asarray(Table.read(f)["source_id"], np.int64) for f in a.lists]))
    todo = want[~np.isin(want, cache["source_id"])]
    print(f"{len(want)} sources, {len(todo)} without colour", flush=True)
    for k, lo in enumerate(range(0, len(todo), a.chunk)):
        if a.max_chunks and k >= a.max_chunks:
            break
        t0 = time.time()
        r = query(todo[lo:lo + a.chunk])
        new = Table(dict(source_id=np.asarray(r["source_id"], np.int64),
                         bp_rp=np.ma.filled(np.ma.asarray(r["bp_rp"], dtype=float), np.nan)))
        cache = unique(vstack([cache, new]), keys="source_id")
        tmp = COLOUR_CACHE.with_suffix(".fill.tmp.ecsv")
        cache.write(tmp, overwrite=True); tmp.replace(COLOUR_CACHE)
        print(f"chunk {k}: {len(new)} rows ({np.isnan(new['bp_rp']).sum()} without bp_rp) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
