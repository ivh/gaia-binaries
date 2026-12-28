"""chi2 against flux ratio for every transit of many pairs (input for a search for variable components).

    uv run scripts/variable_scan.py SAMPLE.parquet IMAGE_DIR OUT_DIR [-j 2]

SAMPLE: rows of the catalogue (source_id, library, bp_rp, dra, ddec, mu_ra, mu_dec, tref). IMAGE_DIR holds <tile>/<source_id>.parquet.
Writes OUT_DIR/<source_id>.npz (tid, t [d since J2010.0], sep [mas], n CCD windows, chi2[transit, f], fgrid); finished stars are skipped.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
import variable_component as V  # noqa: E402
from paths import FITS  # noqa: E402

LIB = {}


def scan(job):
    c, images, out = job
    sid = c["source_id"]
    try:
        L._COLOURS = {sid: c["bp_rp"]}
        if c["library"] not in LIB:
            LIB[c["library"]] = L.cached_lsfs("data/epoch_image/templates_" + ("faint_all" if c["library"] == "faint" else "all"))
        transits = {}
        for w in L.read_windows(images / c["tile"] / f"{sid}.parquet", g=c["g"] if c.get("n_drop_gate") is not None else None):
            transits.setdefault(w["tid"], []).append(w)
        r = [V.transit_chi2(ws, LIB[c["library"]], c) for ws in transits.values()]
        tmp = out / f".{sid}.npz"
        np.savez_compressed(tmp, tid=list(transits), t=[(ws[0]["year"] - 2010) * 365.25 for ws in transits.values()],
                            sep=[x[1] for x in r], n=[len(ws) for ws in transits.values()], chi2=[x[0] for x in r], fgrid=V.FGRID)
        tmp.rename(out / f"{sid}.npz")
        return f"{sid} ok"
    except Exception as err:  # noqa: BLE001 -- one bad star must not stop the batch
        return f"{sid} FAILED {err!r}"


def main():
    L.match_fits(f"{FITS}/fits")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample"); ap.add_argument("images", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("-j", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, a.images, a.out) for c in pq.read_table(a.sample).to_pylist() if not (a.out / f"{c['source_id']}.npz").exists()]
    with ProcessPoolExecutor(a.j) as pool:
        for i, line in enumerate(pool.map(scan, jobs)):
            print(f"{i + 1}/{len(jobs)} {line}", flush=True)


if __name__ == "__main__":
    main()
