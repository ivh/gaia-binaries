"""Larger null sample for testing an LSF: low-RUWE stars and NSS nulls, stratified in G, none of them used to derive an LSF.

    uv run scripts/null_sample.py select     # -> selections/nulls_v2.ecsv
    uv run scripts/null_sample.py fetch      # epoch images from our mirror -> data/epoch_image/nulls_v2/

lowruwe: 1 % control, RUWE < 1.2, multi-peak <= 2 %, no NSS solution; half of each G bin above the 90th percentile of A_h of single stars, where there are
enough. The NSS nulls lack such shapes. nss: astrometric NSS orbit with a(1+e) < 10 mas (qvalue.null_mask), targets and control. Low-RUWE stars do not
represent targets with a high RUWE, and a few are real pairs; the class in the v1 catalogue is not used for the selection.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
OUT, IMAGES = ROOT / "selections/nulls_v2.ecsv", ROOT / "data/epoch_image/nulls_v2"
G_BINS, PER_BIN, SEED = [6, 9, 10, 10.5, 11, 11.3, 11.6, 12.2, 12.6, 13], 100, 26


def select():
    import qvalue
    used = {int(m[1]) for d in ("data/epoch_image", "data/lsf_red/images", "data/dpac_check/images") for p in (ROOT / d).rglob("*")
            if p.suffix in (".csv", ".parquet") and (m := re.fullmatch(r"(?:inj\w*_)?(\d{15,19})", p.stem)) and "nulls_v2" not in p.parts}
    cat = {k: pd.read_parquet(ROOT / f"data/catalogue/{k}.parquet") for k in ("control", "fullrun")}
    c = cat["control"]
    low = c[(c.ruwe < 1.2) & (c.mp <= 2) & c.nss_type.isna() & (c.bad_frac < 0.05) & (c.status == "ok") & (c.n_win >= 200)]
    nss = pd.concat([x[qvalue.null_mask(x) & (x.n_win >= 200)] for x in cat.values()]).drop_duplicates("source_id")
    rng, o = np.random.default_rng(SEED), []
    for kind, t in (("lowruwe", low), ("nss", nss)):
        t = t[~t.source_id.isin(used)]
        for a, b in zip(G_BINS[:-1], G_BINS[1:]):
            s = t[(t.g >= a) & (t.g < b)]
            parts = [s[s.hamp_rel >= 1], s[~(s.hamp_rel >= 1)]] if kind == "lowruwe" else [s]
            n = min(PER_BIN // len(parts), len(parts[0]))
            for q, m in zip(parts, (n, PER_BIN - n)):
                o.append(q.iloc[rng.permutation(len(q))[:m]].assign(kind=kind))
    o = pd.concat(o)[["source_id", "tile", "kind", "g", "bp_rp", "ruwe", "hamp", "hamp_rel", "ecl_lat", "n_win"]].reset_index(drop=True)
    print(o.assign(high=o.hamp_rel >= 1, red=o.bp_rp > 1.7).groupby(["kind", pd.cut(o.g, G_BINS, right=False)], observed=True).agg(n=("g", "size"), high_Ah=("high", "sum"), red=("red", "sum")).to_string())
    Table.from_pandas(o).write(OUT, overwrite=True)


def fetch():
    from full_run import from_mirror
    t, t0, bad = Table.read(OUT), time.time(), []
    for i, r in enumerate(t):
        bad += from_mirror(str(r["tile"]), [int(r["source_id"])], IMAGES)
        if i % 200 == 199:
            print(f"{i + 1}/{len(t)}, {time.time() - t0:.0f} s, missing {len(bad)}", flush=True)
    print("done, missing:", bad)


if __name__ == "__main__":
    {"select": select, "fetch": fetch}[sys.argv[1]]()
