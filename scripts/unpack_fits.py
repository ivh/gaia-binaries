"""Archive of fits from the server (neon.py pack) -> one table per model, without unpacking a million small files (slow, above all with a virus scanner).

    uv run scripts/unpack_fits.py ARCHIVE.tar.zst

Writes ROOT/FITS/{lin,quad}.parquet (all numbers of the fits, index source_id), {lin,quad}_failed.parquet, ROOT/FITS/LSF and the tile markers ROOT/fetched/*.done.
ingest.fits_table uses these tables, and single files in ROOT/FITS/{lin,quad}/ for the stars that are not in them. Single fits (figures): tar -xf ARCHIVE PATH.
"""
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ingest import parse_fit


def main():
    archive, t0 = sys.argv[1], time.time()
    rows, failed, bad, marks = {}, {}, [], []
    with tarfile.open(archive, "r|zst") as tar:
        for m in tar:
            if not m.isfile():
                continue
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts:
                sys.exit(f"unexpected path {p}")
            if p.name.endswith("_joint.ecsv"):
                r = parse_fit(tar.extractfile(m).read().decode())
                if r is None:
                    bad.append(m.name)  # was being written when the archive was made
                else:
                    rows.setdefault(p.parent, {})[int(p.name[:-11])] = r
            elif p.suffix == ".failed":
                failed.setdefault(p.parent, []).append(int(p.stem))
            elif p.name == "LSF":
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(tar.extractfile(m).read())
            elif p.suffix == ".done":
                marks.append(p)
    for d, r in rows.items():
        t = pd.DataFrame.from_dict(r, orient="index").apply(pd.to_numeric, errors="coerce")
        t.index = t.index.astype(np.int64)
        d.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(d.with_name(d.name + ".parquet"))
        pd.DataFrame(dict(source_id=np.array(failed.get(d, []), np.int64))).to_parquet(d.with_name(d.name + "_failed.parquet"))
        print(f"{d}: {len(t)} fits, {len(failed.get(d, []))} failed", flush=True)
    for p in marks:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    print(f"{len(marks)} tile markers, unreadable: {bad or 'none'}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
