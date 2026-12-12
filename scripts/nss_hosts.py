"""Injection hosts from the in-sample NSS nulls (astrometric orbit, a(1+e) < 10 mas, classed null), stratified in
|ecliptic latitude|, with their full-run epoch images linked into one directory for inject_grid.py.

    uv run scripts/nss_hosts.py CATALOGUE.parquet G0 G1 N_PER_BIN OUT.ecsv HOSTDIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

BETA = [0, 10, 20, 35, 55, 90]

cat, g0, g1, n, out, hostdir = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], Path(sys.argv[6])
d = pd.read_parquet(cat)
d = d[(d.cls == "null") & d.nss_type.isin(["Orbital", "AstroSpectroSB1"]) & (d.nss_rmax.astype(float) < 10)
      & (d.warn == "") & (d.g >= g0) & (d.g < g1)]
d = d.assign(img=[Path(f"data/fullrun/images/{t}/{s}.parquet") for t, s in zip(d.tile, d.source_id)])
d = d[[p.exists() for p in d.img]]
beta = np.abs(d.ecl_lat.astype(float))
rng = np.random.default_rng(12)
pick = pd.concat([x.iloc[rng.permutation(len(x))[:n]] for _, x in d.groupby(pd.cut(beta, BETA), observed=True)])
hostdir.mkdir(parents=True, exist_ok=True)
for s, p in zip(pick.source_id, pick.img):
    link = hostdir / f"{s}.parquet"
    if not link.exists():
        link.symlink_to(p.resolve())
Table.from_pandas(pick[["source_id", "g", "bp_rp", "ecl_lat", "ruwe", "nss_type", "nss_rmax", "tile"]].reset_index(drop=True)).write(out, overwrite=True)
print(len(pick), "hosts;", pd.cut(np.abs(pick.ecl_lat.astype(float)), BETA).value_counts(sort=False).to_dict())
