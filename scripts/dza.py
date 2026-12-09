"""Random access to Gaia DR4 bulk tables on the DZA mirror (gaia.dzastro.de) via HTTP range requests.

The mirror serves each table as HEALPix-tile tar files of parquet members (rows sorted by
source_id). We index a tile once (tar headers + parquet footers, ~0.1 MB per member), then fetch
only the row groups that contain the wanted sources.

    uv run scripts/dza.py EpochImage OUTDIR id1 id2 ...   (or ids from an .ecsv with source_id)
    uv run scripts/dza.py EpochAstrometry OUTDIR ids --cols source_id,transit_id,...   (page-level, chosen columns)

Writes OUTDIR/<source_id>.parquet (all rows of that source). Index cache: data/dza/index/.
"""

import bisect
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

BASE = "https://xrootd01.desrc.tudastro.de:1095/data-gaia"
ROOT = Path(__file__).resolve().parent.parent / "data" / "dza"
ROOT.mkdir(parents=True, exist_ok=True)
S = requests.Session()
# politeness towards a volunteer mirror: optional cap on the average transfer rate (MB/s)
MAX_MBPS = float(os.environ.get("DZA_MAX_MBPS", "0"))
_RATE = {"t0": None, "bytes": 0}


def _throttle(nbytes):
    if MAX_MBPS <= 0:
        return
    if _RATE["t0"] is None:
        _RATE["t0"] = time.time()
    _RATE["bytes"] += nbytes
    ahead = _RATE["bytes"] / (MAX_MBPS * 1e6) - (time.time() - _RATE["t0"])
    if ahead > 0:
        time.sleep(ahead)
    elif ahead < -2:
        # idle time (tile indexing, retries, pauses) must not bank credit for a later full-speed burst
        _RATE["t0"], _RATE["bytes"] = time.time(), 0


def get(url, a, n, tries=8):
    for k in range(tries):
        try:
            r = S.get(url, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=600)
            r.raise_for_status()
            if len(r.content) != n:
                raise IOError(f"short read {len(r.content)} of {n}")
            _throttle(n)
            return r.content
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            print(f"  retry {k + 1}: {type(e).__name__}", file=sys.stderr, flush=True)
            time.sleep(5 * (k + 1))


def tiles():
    fn = ROOT / "healpix-tiles-min-max-source-id.csv"
    if not fn.exists():
        fn.write_bytes(requests.get("https://gaia.dzastro.de/healpix-tiles-min-max-source-id.csv", timeout=120).content)
    rows = [(int(r["min_source_id"]), int(r["max_source_id"]), r["region"].split("=")[1]) for r in csv.DictReader(fn.open())]
    rows.sort()
    return rows


_TILES = None


def tile_of(sid):
    global _TILES
    if _TILES is None:
        _TILES = tiles()
    i = bisect.bisect_right([r[0] for r in _TILES], sid) - 1
    lo, hi, reg = _TILES[i]
    if not lo <= sid <= hi:
        raise KeyError(f"{sid} not in any tile")
    return reg


class Sparse(io.RawIOBase):
    """Read-only file over byte chunks already fetched (or fetched on demand) from one tar member."""

    def __init__(self, url, off, size):
        self.url, self.off, self.size, self.pos, self.chunks = url, off, size, 0, []

    def prefetch(self, a, n):
        self.chunks.append((a, get(self.url, self.off + a, n)))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, p, wh=0):
        self.pos = p if wh == 0 else (self.pos + p if wh == 1 else self.size + p)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for a, b in self.chunks:
            if a <= self.pos and self.pos + n <= a + len(b):
                d = b[self.pos - a:self.pos - a + n]
                self.pos += n
                return d
        self.prefetch(self.pos, max(n, 1 << 16))
        return self.read(n)

    def readinto(self, buf):
        d = self.read(len(buf))
        buf[:len(d)] = d
        return len(d)


def index_tile(table, reg):
    """Members of the tile tar and, per parquet member, row groups with source_id range and byte span."""
    cache = ROOT / "index" / f"{table}-{reg}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/tiles/{table}/{table}-{reg}.tar"
    members, off, longname = [], 0, None
    t0 = time.time()
    while True:
        h = get(url, off, 512)
        if h == b"\0" * 512:
            break
        size = int(h[124:136].strip(b"\0 ") or b"0", 8)
        typ, name = h[156:157], h[0:100].rstrip(b"\0").decode()
        data = off + 512
        if typ == b"L":
            longname = get(url, data, size).rstrip(b"\0").decode()
        elif (longname or name).endswith(".parquet"):
            members.append(dict(name=longname or name, off=data, size=size))
            longname = None
        else:
            longname = None
        off = data + ((size + 511) // 512) * 512
    for m in members:
        f = Sparse(url, m["off"], m["size"])
        tail = get(url, m["off"] + m["size"] - 8, 8)
        flen = int.from_bytes(tail[:4], "little")
        f.prefetch(m["size"] - 8 - flen, flen + 8)
        md = pq.ParquetFile(f).metadata
        ci = md.schema.to_arrow_schema().names.index("source_id")
        rgs = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            cols = [rg.column(i) for i in range(rg.num_columns)]
            starts = [c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset for c in cols]
            a = min(starts); b = max(s + c.total_compressed_size for s, c in zip(starts, cols))
            st = rg.column(ci).statistics
            rgs.append(dict(lo=int(st.min), hi=int(st.max), a=a, n=b - a, rows=rg.num_rows))
        m["row_groups"] = rgs
        m["footer"] = [m["size"] - 8 - flen, flen + 8]
    cache.write_text(json.dumps(dict(url=url, members=members)))
    print(f"indexed {table}-{reg}: {len(members)} members ({time.time() - t0:.0f}s)", flush=True)
    return dict(url=url, members=members)


# columns actually used downstream; None = all. Skipping sm_samples alone saves ~21 % per row group.
COLUMNS = {
    # exactly the columns lsf.read_windows uses; AC positions/sizes, background and flags cost ~1.6 MB per
    # source in page-level reads and are not needed for the AL profiles
    "EpochImage": ["source_id", "transit_id", "ccd_row", "g_class", "gates", "n_samp_al", "n_samp_ac",
                   "sample_pos_al", "sample_size_al", "scan_pos_angle", "af19_samples"],
}


def column_ranges(md, gi, cols, merge_gap=1 << 16):
    """Byte ranges (within the member) of the wanted column chunks of row group gi, adjacent ones merged."""
    rg = md.row_group(gi)
    names = md.schema.to_arrow_schema().names
    rr = []
    for j in range(rg.num_columns):
        if names[j] not in cols:
            continue
        c = rg.column(j)
        a = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        rr.append([a, a + c.total_compressed_size])
    rr.sort()
    out = [rr[0]]
    for a, b in rr[1:]:
        if a - out[-1][1] <= merge_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b - a) for a, b in out]


def fetch(table, sids, outdir, columns="default", pages=True):
    """Write <outdir>/<sid>.parquet for each wanted source (row groups shared between sources are read once)."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    want = [int(s) for s in sids if not (outdir / f"{int(s)}.parquet").exists()]
    jobs = {}
    for sid in want:
        idx = index_tile(table, tile_of(sid))
        hit = [(mi, gi) for mi, m in enumerate(idx["members"]) for gi, g in enumerate(m["row_groups"]) if g["lo"] <= sid <= g["hi"]]
        if not hit:
            print(f"{sid}: not found in {table}", flush=True)
            continue
        for mi, gi in hit:
            jobs.setdefault((idx["url"], mi, gi), (idx, set()))[1].add(sid)
    cols = COLUMNS.get(table) if columns == "default" else columns
    got = {}
    if pages and cols:
        # page-level reads (~20x less traffic than column chunks); fall back to chunks on any failure
        for (url, mi, gi), (idx, ss) in list(jobs.items()):
            t0 = time.time(); st = {}
            try:
                tabs = read_rows_pages(url, idx["members"][mi], gi, ss, cols, st)
            except Exception as e:  # noqa: BLE001
                print(f"  page-level read failed ({type(e).__name__}: {e}); using column chunks", flush=True)
                continue
            for t in tabs:
                got.setdefault(int(t.column("source_id")[0].as_py()), []).append(t)
            del jobs[(url, mi, gi)]
            print(f"  row group {mi}/{gi}: {st['bytes'] / 1e6:.1f} MB (pages) in {time.time() - t0:.1f}s, {len(ss)} wanted", flush=True)
    for (url, mi, gi), (idx, ss) in jobs.items():
        m = idx["members"][mi]; g = m["row_groups"][gi]
        t0 = time.time()
        f = Sparse(url, m["off"], m["size"])
        f.prefetch(*m["footer"])
        pf = pq.ParquetFile(f)
        if cols:
            nbytes = 0
            for a, n in column_ranges(pf.metadata, gi, cols):
                f.prefetch(a, n); nbytes += n
        else:
            f.prefetch(g["a"], g["n"]); nbytes = g["n"]
        tab = pf.read_row_group(gi, columns=cols)
        sel = pc.is_in(tab.column("source_id"), value_set=pa.array(sorted(ss), pa.int64()))
        sub = tab.filter(sel)
        for sid in ss:
            got.setdefault(sid, []).append(sub.filter(pc.equal(sub.column("source_id"), sid)))
        print(f"  row group {mi}/{gi}: {nbytes / 1e6:.0f} of {g['n'] / 1e6:.0f} MB in {time.time() - t0:.1f}s, {len(ss)} wanted", flush=True)
    for sid, parts in got.items():
        t = pa.concat_tables(parts, promote_options="default")
        pq.write_table(t, outdir / f"{sid}.parquet")
        print(f"{sid}: {t.num_rows} rows", flush=True)


# ---------------------------------------------------------------- page-level reads
# The DZA parquet files carry the parquet page index (OffsetIndex per column chunk), so instead of
# whole column chunks (~60 MB for af19_samples) we fetch only the pages holding the wanted rows
# (~1 MB) and let pyarrow decode them from a minimal, valid parquet file built per column.

def _thrift():
    from fastparquet import cencoding
    return cencoding


def _prune_schema(schema, top_name):
    """Root element plus the subtree of one top-level field (schema is a depth-first flattened tree)."""
    def size(i):
        n, k = 1, schema[i].num_children or 0
        j = i + 1
        for _ in range(k):
            s = size(j); n += s; j += s
        return n
    out, i = [], 1
    while i < len(schema):
        s = size(i)
        if schema[i].name.decode() == top_name:
            out = schema[i:i + s]
            break
        i += s
    root = schema[0]  # caller passes a freshly parsed footer, so modifying in place is safe
    root.num_children = 1
    return [root] + list(out)


def _mini_parquet(foot, gi, ci, blob, dict_len, page_hdrs, nrows):
    """Minimal parquet file: one row group, one column, the given pages. The footer is re-parsed and
    modified in place (fastparquet ThriftObject copies do not reliably accept new attributes)."""
    ce = _thrift()
    f = ce.from_buffer(foot[:-8], "FileMetaData")
    rg = f.row_groups[gi]
    cc = rg.columns[ci]
    md = cc.meta_data
    md.dictionary_page_offset = 4 if dict_len else None
    md.data_page_offset = 4 + dict_len
    md.total_compressed_size = len(blob)
    md.total_uncompressed_size = sum(u for _, u, _ in page_hdrs)
    md.num_values = sum(v for v, _, _ in page_hdrs if v is not None)
    md.statistics = None
    md.encoding_stats = None
    cc.file_offset = 4
    cc.offset_index_offset = cc.offset_index_length = None
    cc.column_index_offset = cc.column_index_length = None
    rg.columns = [cc]; rg.num_rows = nrows; rg.total_byte_size = md.total_uncompressed_size
    rg.file_offset = 4; rg.total_compressed_size = len(blob); rg.sorting_columns = None
    top = md.path_in_schema[0]
    f.schema = _prune_schema(f.schema, top.decode() if isinstance(top, bytes) else top)
    f.column_orders = [f.column_orders[ci]] if f.column_orders else None
    f.num_rows = nrows; f.row_groups = [rg]; f.key_value_metadata = None
    meta = f.to_bytes()
    return b"PAR1" + blob + meta + len(meta).to_bytes(4, "little") + b"PAR1"


def read_rows_pages(url, member, gi, sids, cols, stats=None):
    """Rows of the wanted source_ids from row group gi of one tar member, fetching only the needed pages."""
    ce = _thrift()
    m = member
    foot = get(url, m["off"] + m["footer"][0], m["footer"][1])
    fmd = ce.from_buffer(foot[:-8], "FileMetaData")
    rg = fmd.row_groups[gi]
    names = [c.meta_data.path_in_schema[0] for c in rg.columns]
    names = [n.decode() if isinstance(n, bytes) else n for n in names]
    nb = [0]

    def column_rows(ci, r0, r1):
        """pyarrow table of column ci covering rows [r0, r1] (row-group indices) and its first row index."""
        c = rg.columns[ci]
        oi = ce.from_buffer(get(url, m["off"] + c.offset_index_offset, c.offset_index_length), "OffsetIndex")
        pl = oi.page_locations
        firsts = [p.first_row_index for p in pl] + [rg.num_rows]
        sel = [k for k in range(len(pl)) if firsts[k] <= r1 and firsts[k + 1] > r0]
        a, b = pl[sel[0]].offset, pl[sel[-1]].offset + pl[sel[-1]].compressed_page_size
        md = c.meta_data
        dict_bytes = b""
        if md.dictionary_page_offset:
            dict_bytes = get(url, m["off"] + md.dictionary_page_offset, md.data_page_offset - md.dictionary_page_offset)
        pages = get(url, m["off"] + a, b - a)
        nb[0] += len(pages) + len(dict_bytes)
        # header lengths from the byte spans (re-serialising a header need not reproduce its length):
        # offset-index page size = header + compressed payload; the dictionary page spans up to the data
        def hdr(blob, span):
            ph = ce.from_buffer(blob[:min(len(blob), 4096)], "PageHeader")
            nv = ph.data_page_header.num_values if ph.data_page_header else (
                ph.data_page_header_v2.num_values if ph.data_page_header_v2 else None)
            hl = span - ph.compressed_page_size
            return (nv, ph.uncompressed_page_size + hl, hl)
        hdrs = [hdr(dict_bytes, len(dict_bytes))] if dict_bytes else []
        for k in sel:
            o = pl[k].offset - a
            hdrs.append(hdr(pages[o:o + pl[k].compressed_page_size], pl[k].compressed_page_size))
        mini = _mini_parquet(foot, gi, ci, dict_bytes + pages, len(dict_bytes), hdrs, firsts[sel[-1] + 1] - firsts[sel[0]])
        return pq.read_table(io.BytesIO(mini)), firsts[sel[0]]

    # rows of the wanted sources (rows are sorted by source_id)
    si = names.index("source_id")
    st, s0 = column_rows(si, 0, rg.num_rows - 1)
    srcs = st.column(0).to_numpy()
    out = []
    for sid in sorted(sids):
        rows = np.nonzero(srcs == sid)[0]
        if len(rows) == 0:
            continue
        r0, r1 = int(rows[0]), int(rows[-1])
        parts = {}
        for name in cols:
            t, f0 = column_rows(names.index(name), r0, r1)
            parts[name] = t.column(0).slice(r0 - f0, r1 - r0 + 1)
        out.append(pa.table(parts))
    if stats is not None:
        stats["bytes"] = stats.get("bytes", 0) + nb[0]
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    cols = "default"
    if "--cols" in args:
        k = args.index("--cols")
        cols = args[k + 1].split(",")
        del args[k:k + 2]
    table, outdir = args[0], args[1]
    ids = []
    for a in args[2:]:
        if a.endswith(".ecsv"):
            from astropy.table import Table
            ids += [int(x) for x in Table.read(a)["source_id"]]
        else:
            ids.append(int(a))
    fetch(table, ids, outdir, columns=cols)
