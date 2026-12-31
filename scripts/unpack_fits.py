"""Archive of fits from the server (neon.py pack) -> one table per model, without unpacking a million small files (slow, above all with a virus scanner).

    uv run scripts/unpack_fits.py ARCHIVE.tar.zst
    uv run scripts/unpack_fits.py ROOT/FITS ...     # the same tables from the single files of a folder (made on this machine)

Writes ROOT/FITS/{lin,quad}.parquet (all numbers of the fits, index source_id), {lin,quad}_failed.parquet, ROOT/FITS/LSF and the tile markers ROOT/fetched/*.done.
ingest.fits_table uses these tables, and single files in ROOT/FITS/{lin,quad}/ for the stars that are not in them. Single fits (figures): tar -xf ARCHIVE PATH.
"""
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ingest import parse_fit, read_fit


def write(d, rows, failed):
    t = pd.DataFrame.from_dict(rows, orient="index").apply(pd.to_numeric, errors="coerce")
    t.index = t.index.astype(np.int64)
    d.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(d.with_name(d.name + ".parquet"))
    pd.DataFrame(dict(source_id=np.array(failed, np.int64))).to_parquet(d.with_name(d.name + "_failed.parquet"))
    print(f"{d}: {len(t)} fits, {len(failed)} failed", flush=True)


def from_folder(d):
    names = [p.name for p in d.iterdir()]
    have = [n for n in names if n.endswith("_joint.ecsv")]
    with ThreadPoolExecutor(32) as ex:
        rows = {int(n[:-11]): r for n, r in zip(have, ex.map(lambda n: read_fit(d / n), have)) if r is not None}
    if len(rows) != len(have):
        sys.exit(f"{d}: {len(have) - len(rows)} unreadable fits")
    write(d, rows, [int(n[:-7]) for n in names if n.endswith(".failed")])


def main():
    if Path(sys.argv[1]).is_dir():
        for x in sys.argv[1:]:
            for m in ("lin", "quad"):
                from_folder(Path(x) / m)
        return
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
        write(d, r, failed.get(d, []))
    for p in marks:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    print(f"{len(marks)} tile markers, unreadable: {bad or 'none'}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
