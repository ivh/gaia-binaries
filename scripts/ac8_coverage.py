"""Audit AC masking and the nominal vs usable sample for each pair of fits."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ac8_library import BASE
from lsf import REV_MIN, transit_rev


def coverage(path):
    counts = []
    for r in pq.read_table(path).to_pylist():
        if r["g_class"] > 1 or transit_rev(r["transit_id"]) < REV_MIN:
            continue
        blocks = [np.asarray(w, float) for w in r["af19_samples"] if w is not None]
        if not blocks:
            continue
        flat = np.concatenate(blocks)
        k = 0
        for i in range(1, 10):
            al, ac = r["n_samp_al"][i], r["n_samp_ac"][i]
            if not al * ac:
                continue
            w = flat[k:k+al*ac].reshape(al, ac)
            k += al * ac
            if i == 1 or r["gates"][i] >= 64 or not np.isfinite(r["sample_pos_al"][i]):
                continue
            p = np.nansum(w, axis=1)
            if not 2 <= p.argmax() <= al - 3 or p.max() <= 0:
                continue
            populated = (np.nan_to_num(w) != 0).any(axis=0)
            counts.append((populated.sum(), populated[2:-2].sum(), np.nansum(w[:, 2:-2]) > 0))
    n, m, ok = np.asarray(counts).T
    return dict(raw=len(n), common=int(ok.sum()), incomplete=int((n < 12).sum()),
                partial_centre=int(((m < 8) & (ok > 0)).sum()), blank=int((m == 0).sum()))


if __name__ == "__main__":
    cat = pd.read_csv(BASE / "selection.csv")
    summary = []
    for s in cat.itertuples():
        row = coverage(BASE / "images" / f"{s.source_id}.parquet")
        if row["raw"] != s.n_win:
            raise ValueError(f"{s.source_id} expected {s.n_win} got {row['raw']}")
        summary.append(dict(source_id=s.source_id, group=s.group, **row))
    out = pd.DataFrame(summary)
    out.to_csv(BASE / "coverage.csv", index=False)
    print(out.groupby("group").sum(numeric_only=True).drop(columns="source_id"))
