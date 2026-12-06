"""Batched, retrying DataLink download (one CSV per source, existing files skipped).

    uv run scripts/fetch_datalink.py EPOCH_IMAGE outdir id1 id2 ...   (or ids from an .ecsv with source_id)
"""

import sys
import time
from pathlib import Path

import requests
from astropy.table import Table

URL = "https://gea.esac.esa.int/data-server/data"
rtype, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ids = []
for a in sys.argv[3:]:
    ids += [str(x) for x in Table.read(a)["source_id"]] if a.endswith(".ecsv") else [a]
todo = [i for i in ids if not (out / f"{i}.csv").exists()]
print(f"{len(ids)} ids, {len(todo)} to fetch", flush=True)

def fetch(b, max_attempts):
    for attempt in range(max_attempts):
        try:
            r = requests.get(URL, params=dict(RETRIEVAL_TYPE=rtype, ID=",".join(b), RELEASE="Gaia DR4",
                                              FORMAT="csv", DATA_STRUCTURE="DATAMODEL_GAIA"), timeout=900)
            r.raise_for_status()
            if not r.text.startswith("solution_id"):
                raise ValueError(r.text[:200])
            return r.text
        except Exception as e:  # noqa: BLE001 — server resets connections constantly under load
            if attempt % 10 == 9:
                print(f"  {b[0]}…: {type(e).__name__} (attempt {attempt + 1})", flush=True)
            time.sleep(15)
    return None


def save(text, b):
    # DATAMODEL_GAIA puts all requested sources in one table; split per source
    lines = text.splitlines(keepends=True)
    for i in b:
        rows = [ln for ln in lines[1:] if f",{i}," in ln[:60]]
        (out / f"{i}.csv").write_text(lines[0] + "".join(rows))
        print(f"{i}: {len(rows)} rows", flush=True)


batch, failed = 4, []
while todo:
    b, todo = todo[:batch], todo[batch:]
    text = fetch(b, 40)
    if text is not None:
        save(text, b)
        continue
    # a stuck batch may contain one id the server chokes on: retry singly, skip persistent failures
    for i in b:
        text = fetch([i], 40)
        if text is None:
            failed.append(i); print(f"{i}: giving up", flush=True)
        else:
            save(text, [i])
if failed:
    print("failed:", " ".join(failed))
