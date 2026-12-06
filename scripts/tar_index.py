"""List members of a remote (uncompressed) tar via HTTP range requests, without downloading it.

    uv run scripts/tar_index.py URL [max_members]
Prints offset, size and name of each member (GNU long names supported).
"""
import sys

import requests

url = sys.argv[1]
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 50
s = requests.Session()


def get(a, n):
    r = s.get(url, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=120)
    r.raise_for_status()
    return r.content


off, longname, n = 0, None, 0
while n < nmax:
    h = get(off, 512)
    if h == b"\0" * 512:
        break
    size = int(h[124:136].strip(b"\0 ") or b"0", 8)
    typ = h[156:157]
    name = h[0:100].rstrip(b"\0").decode()
    data_off = off + 512
    if typ == b"L":  # GNU long name for the next member
        longname = get(data_off, size).rstrip(b"\0").decode()
    else:
        print(f"{data_off:>14d} {size:>14d}  {longname or name}", flush=True)
        longname = None
        n += 1
    off = data_off + ((size + 511) // 512) * 512
