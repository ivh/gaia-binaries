"""Which sources get the wide-seed refit (joint_fit --wide): one rule on the default fit, applied to every target alike
(nulls included, so that the q-value map stays consistent), and to the control sample in the same way.

    uv run scripts/wide_list.py CATALOGUE.parquet LIST.ecsv OUT.ecsv [--fmax 0.1] [--qmax 0.3]      (done by finalize.py --no-wide)

Fitted sources whose default fit has f < FMAX and q < QMAX. Wide seeds matter only for faint companions (a 5k
random subset: all movers had f < 0.1); the q margin admits sources that the median wide gain (0.5 per window) can lift
over the detection cut. Both models are refitted, so that the model choice compares like with like.
OUT keeps the rows (and columns) of LIST, the full-run target or control list, for scripts/full_run.py. It is frozen with the default fits: an existing one is
not overwritten, and a catalogue that has adopted wide fits is refused.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table


def lin_members(cat, fmax, qmax):
    ok = (cat["status"] == "ok") & (cat["f"] < fmax) & (cat["q"] < qmax)
    return set(cat.loc[ok, "source_id"].astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cat"); ap.add_argument("list"); ap.add_argument("out", type=Path)
    ap.add_argument("--fmax", type=float, default=0.1); ap.add_argument("--qmax", type=float, default=0.3)
    a = ap.parse_args()
    cat = pd.read_parquet(a.cat, columns=["source_id", "status", "f", "q", "wide"])
    if a.out.exists():
        sys.exit(f"{a.out} exists: it is frozen with the default fits")
    if cat["wide"].fillna("").ne("").any():
        sys.exit(f"{a.cat} contains wide fits: use one from finalize.py --no-wide")
    t = Table.read(a.list)
    t = t[np.isin(np.asarray(t["source_id"], np.int64), np.fromiter(lin_members(cat, a.fmax, a.qmax), np.int64))]
    t.meta["comments"] = [f"wide_list.py: f < {a.fmax}, q < {a.qmax} on the default fit"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.write(a.out)
    print(f"{len(t)} sources -> {a.out}")


if __name__ == "__main__":
    main()
