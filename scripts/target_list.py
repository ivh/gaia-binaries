"""Target list for the full run: G < 13, single-star RUWE > 1.4, ipd_frac_multi_peak <= 2, and an IPD harmonic
amplitude above the 90th percentile of single stars at the same |ecliptic latitude| and G (data/hamp_ref.ecsv).

    uv run scripts/target_list.py query      # TAP, chunked by source_id, resumable (data/targets/chunks/)
    uv run scripts/target_list.py control    # 1 % random control: random_index < 2e7, G < 13, no other cut
    uv run scripts/target_list.py build      # apply the amplitude cut, add DZA tiles, sort -> data/targets/*.ecsv

All values come from all_source_astrometry, because gaia_source leaves RUWE and the IPD columns empty for
sources with a non-single-star solution (most of the high-RUWE stars).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyvo
from astropy.table import Table, vstack

sys.path.insert(0, str(Path(__file__).parent))
import dza  # noqa: E402

OUT = Path("data/targets"); CH = OUT / "chunks"
TAPS = [("esa", "https://gea.esac.esa.int/tap-server/tap"), ("ari", "https://gaia.ari.uni-heidelberg.de/tap")]
SID_MAX = 6_917_528_997_577_384_320  # largest possible DR4 source_id (HEALPix level 12, 2^59 * 12)
NCHUNK = 200
COLS = ("source_id, raw_g_mean_mag AS g, ecl_lat, ruwe, ipd_frac_multi_peak AS mp, "
        "ipd_gof_harmonic_amplitude AS hamp, in_gaia_source")


def run(adql, tries=2):
    """ESA async (fast); ARI only as a last resort, synchronously, since its async jobs can hang for hours."""
    for k in range(tries):
        try:
            return pyvo.dal.TAPService(TAPS[0][1]).run_async(adql, maxrec=5_000_000).to_table()
        except Exception as e:  # noqa: BLE001
            print(f"    esa failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(30 * (k + 1))
    raise RuntimeError("ESA failed")


def run_range(lo, hi, depth=0):
    """A source_id range; on repeated failure split it into four (dense regions exceed the job limits)."""
    q = f"""SELECT {COLS} FROM gaiadr4.all_source_astrometry
            WHERE source_id >= {lo} AND source_id < {hi}
              AND raw_g_mean_mag < 13 AND ruwe > 1.4 AND ipd_frac_multi_peak <= 2"""
    try:
        return run(q)
    except RuntimeError:
        if depth < 2:
            e = np.linspace(lo, hi, 5).astype(np.int64)
            print(f"    splitting range (depth {depth + 1})", flush=True)
            return vstack([run_range(a, b, depth + 1) for a, b in zip(e[:-1], e[1:])])
        print("    ESA keeps failing: ARI sync", flush=True)
        return pyvo.dal.TAPService(TAPS[1][1]).run_sync(q, maxrec=5_000_000, timeout=1200).to_table()


def query():
    CH.mkdir(parents=True, exist_ok=True)
    edges = np.linspace(0, SID_MAX, NCHUNK + 1).astype(np.int64)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        f = CH / f"chunk{i:03d}.ecsv"
        if f.exists():
            continue
        t0 = time.time()
        t = run_range(int(lo), int(hi))
        t.write(f)
        print(f"chunk {i:3d}/{NCHUNK}: {len(t):6d} rows, {time.time() - t0:.0f} s", flush=True)


def control():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for lo in range(0, 20_000_000, 2_000_000):
        parts.append(run(f"""SELECT source_id, phot_g_mean_mag AS g FROM gaiadr4.gaia_source
            WHERE random_index >= {lo} AND random_index < {lo + 2_000_000} AND phot_g_mean_mag < 13"""))
        print(f"control random_index {lo}: {len(parts[-1])} rows", flush=True)
    t = vstack(parts)
    t["tile"] = [dza.tile_of(int(s)) for s in t["source_id"]]
    t.sort(["tile", "source_id"])
    t.write(OUT / "control_1pc.ecsv", overwrite=True)
    print(f"control: {len(t)} sources")


def build():
    ref = Table.read("data/hamp_ref.ecsv")
    t = vstack([Table.read(f) for f in sorted(CH.glob("chunk*.ecsv"))])
    # boolean at ESA, integer at ARI: in_gaia_source is filtered here rather than in the query
    t = t[np.array([str(v).strip().lower() in ("1", "true", "t") for v in t["in_gaia_source"]])]
    beta, g = np.abs(np.asarray(t["ecl_lat"], float)), np.asarray(t["g"], float)
    p90 = np.full(len(t), np.nan)
    for r in ref:
        m = (beta >= r["beta0"]) & (beta < r["beta1"]) & (g >= r["g0"]) & (g < r["g1"])
        p90[m] = r["p90"]
    t["hamp_p90"] = p90
    sel = t[np.ma.filled(t["hamp"], 0) > p90]
    sel["tile"] = [dza.tile_of(int(s)) for s in sel["source_id"]]
    sel.sort(["tile", "source_id"])
    sel.write(OUT / "targets.ecsv", overwrite=True)
    print(f"{len(t)} with RUWE > 1.4, mp <= 2, G < 13; {len(sel)} above the p90 amplitude cut "
          f"in {len(set(sel['tile']))} tiles; ~{3.5e-6 * len(sel):.2f} TB of epoch images")


if __name__ == "__main__":
    {"query": query, "control": control, "build": build}[sys.argv[1]]()
