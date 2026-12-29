"""How often the published G of DR4 contains the light of a close neighbour, over the whole catalogue (App. app:dr4pairs, docs/gaia_magn.md).

    uv run scripts/blended_g.py raw                   # raw G of the 71 pairs of resolved_calib (TAP) -> data/blended_g/raw71.ecsv, used by paper_v2.py and position_errors.py
    uv run scripts/blended_g.py tiles [--shard I/N]   # columns of 24 random sky tiles from the DZA mirror (~1.5 GB, a few minutes with 3 shards) -> data/blended_g/columns
    uv run scripts/blended_g.py stats                 # shares by magnitude and separation -> data/blended_g/stats.txt
    uv run scripts/blended_g.py epochs [--shard I/3]  # epoch photometry of 36 pairs with G = 13.2-17 -> data/blended_g/epochs
    uv run scripts/blended_g.py filter                # closure of the raw fluxes and share of the CCD observations DR4 kept, from these

PhotPipe does not remove blended transits (Fabricius+2026, Babusiaux+2026). all_source_astrometry.raw_g_mean_mag leaves out those flagged as blended and is the reference here; resolved_light.py tests it
against the light in the images. (The column of the same name in all_source_photometry was empty for the 71 pairs.) Beyond G = 20 it is too noisy.
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.table import Table
from scipy.spatial import cKDTree

os.environ.setdefault("DZA_MAX_MBPS", "1.6")
sys.path.insert(0, str(Path(__file__).parent))
import dza  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/blended_g"
SEED, N_TILES, N_GAIA_SOURCE = 20261229, 24, 2.0e9
COLUMNS = {
    "GaiaSource": ["source_id", "phot_g_mean_mag"],
    "AllSourceAstrometry": ["source_id", "ra", "dec", "raw_g_mean_mag"],
    "NssResolvedPair": ["source_id", "source_id_secondary", "separation"],
}
ISOLATED = 5000  # mas
G_EDGES = [0, 13, 15, 17, 18, 19, 20]
PAIR_G, PAIR_SEP, PAIR_DG = [(0, 13), (13, 17), (17, 19)], [160, 200, 250, 300, 400, 500, 1000], 2


def tile_names():
    t = [x[2] for x in dza.tiles()]
    random.Random(SEED).shuffle(t)
    return t[:N_TILES]


def raw():
    from astroquery.gaia import Gaia
    m = Table.read(ROOT / "selections/resolved_calib.ecsv")
    ids = ",".join(str(i) for i in [*m["source_id"], *m["source_id_secondary"]])
    a = Gaia.launch_job(f"SELECT source_id, raw_g_mean_mag, blended, blended_transits, matched_transits FROM gaiadr4.all_source_astrometry WHERE source_id IN ({ids})").get_results()
    assert len(a) == 2 * len(m), f"{len(a)} of {2 * len(m)} stars"
    a.write(OUT / "raw71.ecsv", overwrite=True)


def raw_dg(m):
    """Raw G of the secondary minus that of the primary, for the rows of resolved_calib."""
    g = Table.read(OUT / "raw71.ecsv").to_pandas().set_index("source_id").raw_g_mean_mag.astype(float)
    return g.loc[m.source_id_secondary].to_numpy() - g.loc[m.source_id].to_numpy()


def columns(table, reg):
    f = OUT / "columns" / f"{table}-{reg}.parquet"
    if not f.exists():
        idx, parts = dza.index_tile(table, reg), []
        for m in idx["members"]:
            s = dza.Sparse(idx["url"], m["off"], m["size"])
            s.prefetch(*m["footer"])
            p = pq.ParquetFile(s)
            for g in range(len(m["row_groups"])):
                for a, n in dza.column_ranges(p.metadata, g, COLUMNS[table]):
                    s.prefetch(a, n)
                parts.append(p.read_row_group(g, columns=COLUMNS[table]))
                del s.chunks[1:]
        f.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(parts, promote_options="default"), f.with_suffix(".tmp"))
        f.with_suffix(".tmp").rename(f)
        print(f"{f.name}: {f.stat().st_size / 1e6:.0f} MB", flush=True)
    return pd.read_parquet(f, columns=COLUMNS[table])


def stars(reg):
    """gaia_source of one tile with the raw G and the distance to the nearest of all sources."""
    a = columns("AllSourceAstrometry", reg)
    r, d = np.radians(a.ra.to_numpy(float)), np.radians(a.dec.to_numpy(float))
    x = np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]
    a["near"] = cKDTree(x).query(x, k=2)[0][:, 1] * 180 / np.pi * 3.6e6
    s = a.drop(columns=["ra", "dec"]).merge(columns("GaiaSource", reg), on="source_id")
    return s.assign(shift=(s.phot_g_mean_mag - s.raw_g_mean_mag).astype(float))


def pairs(reg, s):
    """Pairs of nss_resolved_pair, b the brighter and f the fainter star in the raw G."""
    s = s.set_index("source_id")[["raw_g_mean_mag", "shift"]].astype(float)
    p = columns("NssResolvedPair", reg)
    p = p[p.source_id.isin(s.index) & p.source_id_secondary.isin(s.index)]
    one, two = s.loc[p.source_id].to_numpy(), s.loc[p.source_id_secondary].to_numpy()
    swap = (two[:, 0] < one[:, 0])[:, None]
    ids = p[["source_id", "source_id_secondary"]].to_numpy()
    (b, f), i = (np.where(swap, two, one), np.where(swap, one, two)), np.where(swap, ids[:, ::-1], ids)
    return pd.DataFrame(dict(reg=reg, sep=p.separation.to_numpy(float), b_id=i[:, 0], f_id=i[:, 1], b=b[:, 0], f=f[:, 0], db=b[:, 1], df=f[:, 1]))


def boot(num, den, n=500):
    """Ratio of the sums over the tiles, and its error from resampled tiles."""
    i = np.random.default_rng(0).integers(0, len(num), (n, len(num)))
    return num.sum() / den.sum(), (num[i].sum(1) / den[i].sum(1)).std()


def stats():
    out = open(OUT / "stats.txt", "w")

    def say(x):
        print(x), print(x, file=out)

    regs, count, pp = tile_names(), [], []
    for reg in regs:
        s = stars(reg)
        pp.append(pairs(reg, s))
        c = s.assign(bin=pd.cut(s.raw_g_mean_mag, G_EDGES, labels=False), isolated=s.near > ISOLATED, wide=s.near > 1500, n=1, d1=s["shift"] < -0.1, d3=s["shift"] < -0.3)
        count.append(c.groupby(["bin", "isolated", "wide"])[["n", "d1", "d3"]].sum().reset_index().assign(reg=reg, total=len(s)))
    c, p = pd.concat(count), pd.concat(pp)
    total = c.groupby("reg").total.first().loc[regs].to_numpy()
    say(f"{len(regs)} tiles, {total.sum() / 1e6:.1f} M rows of gaia_source, {len(p)} pairs of nss_resolved_pair\n")
    base = c[c.isolated].groupby("bin")[["n", "d1", "d3"]].sum()
    base = base.div(base.n, axis=0)
    w = c[c.wide].groupby("bin")[["n", "d1"]].sum()
    say(f"isolated stars (> {ISOLATED} mas) shifted by > 0.1 mag [%], by G {G_EDGES}: {(100 * base.d1).round(3).tolist()}; all beyond 1.5 arcsec: {(100 * w.d1 / w.n).round(3).tolist()}")
    say("published G brighter than the raw one, minus the rate of isolated stars of the same G: % of the stars, millions in gaia_source")
    for hi in (13, 17, 19, 20):
        q, row = c[c.bin < G_EDGES.index(hi)], []
        for k in ("d1", "d3"):
            x = (q[k] - q.n * q.bin.map(base[k])).groupby(q.reg).sum().loc[regs].to_numpy()
            (a, ea), (b, eb) = boot(x, q.groupby("reg").n.sum().loc[regs].to_numpy()), boot(x, total)
            row.append(f"{100 * a:.2f} +- {100 * ea:.2f} %, {N_GAIA_SOURCE * b / 1e6:.2f} +- {N_GAIA_SOURCE * eb / 1e6:.2f} M")
        say(f"  G < {hi}: > 0.1 mag {row[0]}; > 0.3 mag {row[1]}")
    say(f"\npairs with raw dG < {PAIR_DG}, by the raw G of the brighter star: brighter one > 0.1 mag too bright, fainter one > 0.3 mag, either [%]")
    for lo, hi in PAIR_G:
        for a, b in zip(PAIR_SEP[:-1], PAIR_SEP[1:]):
            q = p[p.b.between(lo, hi) & (p.f - p.b < PAIR_DG) & p.sep.between(a, b)]
            e = (q.db < -0.1) | (q.df < -0.3)
            g = e.groupby(q.reg).agg(["sum", "size"]).to_numpy(float)
            say(f"  G {lo}-{hi}, {a}-{b} mas: {len(q):5d} pairs  {100 * (q.db < -0.1).mean():4.1f}  {100 * (q.df < -0.3).mean():4.1f}  {100 * e.mean():4.1f} +- {100 * boot(g[:, 0], g[:, 1])[1]:.1f}")


def epoch_sample():
    """12 pairs in each of the first three tiles."""
    o = []
    for reg in tile_names()[:3]:
        p = pairs(reg, stars(reg))
        o.append(p[p.b.between(13.2, 17) & (p.f - p.b < PAIR_DG) & p.sep.between(170, 300)].sample(12, random_state=SEED % 2**32))
    return o


def epochs(shard):
    q = epoch_sample()
    q = pd.concat(q if shard is None else [q[shard[0]]])
    dza.fetch("EpochPhotometry", [*q.b_id, *q.f_id], OUT / "epochs", columns=["source_id", "transit_id", "g_mag", "phot_ccd_proc_flags"])


def kept(flags):
    """Per AF CCD: left out before the averaging (bit 6), rejected as outlier (bit 7), used."""
    v = np.array([f[1:10] for f in flags], int)
    return np.array([v.size, (v >> 6 & 1).sum(), ((v >> 7 & 1) & ~(v >> 6 & 1)).sum(), (v >> 6 & 3 == 0).sum()])


def filtered():
    close, n = [], {}
    for x in pd.concat(epoch_sample()).itertuples():
        both = -2.5 * np.log10(10 ** (-0.4 * x.b) + 10 ** (-0.4 * x.f))
        limit, blends = (x.b + both) / 2, []
        for who, i in (("brighter", x.b_id), ("fainter", x.f_id)):
            e = pd.read_parquet(OUT / f"epochs/{i}.parquet").dropna(subset="g_mag")
            k = e.g_mag < limit
            blends.append(e.g_mag[k])
            for lab, q in (("blended", e[k]), ("clean", e[~k])):
                if len(q):
                    n[who, lab] = n.get((who, lab), 0) + kept(q.phot_ccd_proc_flags)
        blends = pd.concat(blends)
        if len(blends) > 2:
            close.append(blends.median() - both)
    close = np.array(close)
    print(f"level of the blended transits minus the sum of the raw fluxes, {len(close)} pairs: median {np.median(close):+.3f}, rms {np.sqrt((close**2).mean()):.3f} mag")
    for k, (m, pre, clip, used) in sorted(n.items()):
        print(f"{' '.join(k):17s}: {m:6d} CCD observations, left out before {100 * pre / m:.0f} %, clipped {100 * clip / m:.0f} %, used {100 * used / m:.0f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["raw", "tiles", "stats", "epochs", "filter"])
    ap.add_argument("--shard", type=lambda s: tuple(int(x) for x in s.split("/")))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "raw":
        raw()
    elif a.what == "tiles":
        i, n = a.shard or (0, 1)
        for reg in tile_names()[i::n]:
            for t in COLUMNS:
                columns(t, reg)
    elif a.what == "stats":
        stats()
    elif a.what == "epochs":
        epochs(a.shard)
    else:
        filtered()
