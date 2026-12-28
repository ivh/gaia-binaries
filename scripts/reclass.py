"""Re-apply the window exclusion (ingest.apply_gates), the separation limit and its warnings (ingest.apply_range) to finished catalogues, without the fit files.
A full ingest gives the same classes as long as the q map is the same; finalize.py also rebuilds the map without the excluded stars.

    uv run scripts/reclass.py data/catalogue_v2/fullrun.parquet data/xmatch [data/catalogue_v2/control.parquet data/xmatch_control]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from ingest import apply_gates, apply_range  # noqa: E402

for cat_path, xmatch in zip(sys.argv[1::2], sys.argv[2::2]):
    cat = pd.read_parquet(cat_path)
    before = cat["cls"].value_counts()
    apply_gates(cat, xmatch)
    apply_range(cat, xmatch)
    cat.to_parquet(cat_path, index=False)
    print(cat_path)
    print(pd.DataFrame({"before": before, "after": cat["cls"].value_counts()}).to_string())
