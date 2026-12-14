"""Which sources get the wide-seed refit (joint_fit --wide): one rule on the default fit, applied to every target alike
(nulls included, so that the q-value map stays consistent), and to the control sample in the same way.

    uv run scripts/wide_list.py lin  CATALOGUE.parquet LIST.ecsv OUT.ecsv [--fmax 0.1] [--qmax 0.3]
    uv run scripts/wide_list.py quad CATALOGUE.parquet LIST.ecsv ROOT OUT.ecsv [--fits fits_wide] [--gain 0.1]

lin: fitted sources whose default fit has f < FMAX and q < QMAX. Wide seeds matter only for faint companions (a 5k
random subset: all movers had f < 0.1); the q margin admits sources that the median wide gain (0.5 per window) can lift
over the detection cut. quad: members of the lin rule whose wide linear fit found a better minimum (chi2 lower by more
than GAIN per window) or whose chosen model is quadratic, so that the model choice compares like with like.
OUT keeps the rows (and columns) of LIST, the full-run target or control list, for scripts/full_run.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

from ingest import read_fit


def lin_members(cat, fmax, qmax):
    ok = (cat["status"] == "ok") & (cat["f"] < fmax) & (cat["q"] < qmax)
    return set(cat.loc[ok, "source_id"].astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["lin", "quad"]); ap.add_argument("cat"); ap.add_argument("list"); ap.add_argument("rest", nargs="+")
    ap.add_argument("--fmax", type=float, default=0.1); ap.add_argument("--qmax", type=float, default=0.3)
    ap.add_argument("--fits", default="fits_wide"); ap.add_argument("--gain", type=float, default=0.1)
    a = ap.parse_args()
    cat = pd.read_parquet(a.cat, columns=["source_id", "status", "f", "q", "model"])
    sel = lin_members(cat, a.fmax, a.qmax)
    if a.mode == "quad":
        root, out = Path(a.rest[0]), a.rest[1]
        quad = set(cat.loc[cat["model"] == "quad", "source_id"].astype(np.int64))
        ids = sorted(sel)

        def gain(s):
            o, w = read_fit(root / "fits" / "lin" / f"{s}_joint.ecsv"), read_fit(root / a.fits / "lin" / f"{s}_joint.ecsv")
            if o is None or w is None:
                return np.nan
            return (float(o["chi2"]) - float(w["chi2"])) / float(o["n_win"])
        with ThreadPoolExecutor(16) as ex:
            g = np.array(list(ex.map(gain, ids)))
        print(f"{len(ids)} lin members, {np.isfinite(g).sum()} with both fits; gain > {a.gain}: {np.sum(g > a.gain)}; "
              f"quad chosen: {len(quad & sel)}")
        sel = {s for s, x in zip(ids, g) if x > a.gain} | (quad & sel)
    else:
        out = a.rest[0]
    t = Table.read(a.list)
    t = t[np.isin(np.asarray(t["source_id"], np.int64), np.fromiter(sel, np.int64))]
    t.meta["comments"] = [f"wide_list.py {a.mode}: f < {a.fmax}, q < {a.qmax} on the default fit"
                          + (f"; wide lin gain > {a.gain}/window or quad chosen" if a.mode == "quad" else "")]
    t.write(out, overwrite=True)
    print(f"{len(t)} sources -> {out}")


if __name__ == "__main__":
    main()
