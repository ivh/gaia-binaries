"""Fits whose mirror start ended lower than the reported best (chi2_opp < chi2): joint_fit before 5e16bb4 kept the
worse solution. The fixed fitter only differs for these, so refitting them is the same as refitting everything.

    uv run scripts/mirror_refit.py LIST.ecsv ROOT [--apply]

Per fit directory ROOT/{fits,fits_wide}/{lin,quad}: count them; with --apply, move their results to
ROOT/premirror/<dir>/<model>/ and write ROOT/mirror_<dir>_<model>.ecsv (rows of LIST) for scripts/full_run.py fit.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from astropy.table import Table

from ingest import fits_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("root"); ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    lst = Table.read(a.list)
    sids = np.asarray(lst["source_id"], np.int64)
    for sub in ("fits", "fits_wide"):
        for model in ("lin", "quad"):
            d = root / sub / model
            if not d.exists():
                continue
            T, _ = fits_table(d, sids)
            bad = T.index[(T["chi2_opp"] < T["chi2"] - 1e-6).to_numpy()]
            print(f"{sub}/{model}: {len(T)} fits, mirror lower in {len(bad)}", flush=True)
            if a.apply and len(bad):
                old = root / "premirror" / sub / model
                old.mkdir(parents=True, exist_ok=True)
                for s in bad:
                    for f in d.glob(f"{s}[._]*"):
                        shutil.move(str(f), old / f.name)
                lst[np.isin(sids, bad.to_numpy())].write(root / f"mirror_{sub}_{model}.ecsv", overwrite=True)


if __name__ == "__main__":
    main()
