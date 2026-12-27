"""Single M dwarfs at G = 13-17 for the red part of the 1-D LSF, and as red nulls for the exoplanet candidates.

    uv run scripts/faint_red.py list           # -> selections/faint_red.ecsv; role 'train' (LSF) or 'null' (never used for the LSF)
    uv run scripts/faint_red.py images K N     # shard K of N -> data/faint/red/; set DZA_MAX_MBPS

Evenly over BP-RP and G, |b| > 15 deg, parallax > 6 mas, RUWE < 1.1, no multiple peaks, no NSS solution (RUWE present in gaia_source). The harmonic amplitude A_h is measured relative to its median at the same ecliptic
latitude. Training stars have a low one; the nulls follow the distribution of the candidates, since false close pairs come with a high A_h.
"""
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

sys.path.insert(0, str(Path(__file__).parent))
from faint_candidates import LIST, OUT, query  # noqa: E402

SEL, IMG = Path("selections/faint_red.ecsv"), OUT / "red"
CB, GB, BETA, NCELL = [1.7, 2.1, 2.5, 3.0, 3.5, 4.5, 7.0], [13, 14, 15, 16, 17], [0, 10, 20, 30, 45, 60, 90.01], 26


def choose():
    from concurrent.futures import ThreadPoolExecutor
    pool = OUT / "red_pool"; pool.mkdir(parents=True, exist_ok=True)

    def cell(x):
        c0, c1, g0, g1 = x; fn = pool / f"{c0}_{g0}.ecsv"
        if not fn.exists():
            lim = 6e7 if c1 <= 3 else 4e8 if c1 <= 3.5 else 2.1e9
            y = query(f"""SELECT TOP 3000 source_id, phot_g_mean_mag AS g, bp_rp, parallax, b, ecl_lat, ruwe, ipd_gof_harmonic_amplitude AS hamp FROM gaiadr4.gaia_source
                WHERE random_index < {lim:.0f} AND parallax > 6 AND parallax_over_error > 20 AND phot_g_mean_mag >= {g0} AND phot_g_mean_mag < {g1} AND bp_rp >= {c0} AND bp_rp < {c1} AND ruwe < 1.1 AND ipd_frac_multi_peak = 0 AND ABS(b) > 15""")
            y["cell"] = f"{c0}-{c1}/{g0}"; y.write(fn); print(fn.stem, len(y), flush=True)
        return Table.read(fn)
    with ThreadPoolExecutor(2) as ex:  # the archive refuses many requests at once
        t = [x for x in ex.map(cell, [(c0, c1, g0, g1) for c0, c1 in zip(CB[:-1], CB[1:]) for g0, g1 in zip(GB[:-1], GB[1:])]) if len(x)]
    t = vstack(t); f = lambda x, c: np.ma.filled(x[c].astype(float), np.nan); bt = np.digitize(np.abs(f(t, "ecl_lat")), BETA); med = np.array([np.nan, *(np.nanmedian(f(t, "hamp")[bt == i]) for i in range(1, len(BETA)))]); t["a_rel"] = f(t, "hamp") / med[bt]
    from astropy.coordinates import SkyCoord
    c = Table.read(LIST); red = c[f(c, "bp_rp") > 1.7]; lat = np.abs(SkyCoord(f(red, "ra"), f(red, "dec"), unit="deg").barycentrictrueecliptic.lat.deg); a = f(red, "hamp") / med[np.digitize(lat, BETA)]
    print("A_h relative to the median: candidates", np.nanpercentile(a, [10, 50, 75, 90]).round(2), " pool", np.nanpercentile(t["a_rel"], [10, 50, 75, 90]).round(2)); rng = np.random.default_rng(21); o = []
    for cell in np.unique(t["cell"]):
        x = t[(t["cell"] == cell) & np.isfinite(t["a_rel"])]; x = x[rng.permutation(len(x))]; low = np.flatnonzero(x["a_rel"] < 1)[:NCELL]; left = [i for i in range(len(x)) if i not in set(low.tolist())]; pick = []
        for want in rng.choice(a[np.isfinite(a)], min(NCELL, len(left))):
            i = min(left, key=lambda k: abs(np.log(max(x["a_rel"][k], 1e-3) / max(want, 1e-3)))); left.remove(i); pick.append(i)
        for role, k in (("train", low), ("null", pick)):
            y = x[k]; y["role"] = role; o.append(y)
    o = vstack(o); o.sort("source_id"); o.write(SEL, overwrite=True)
    for r in ("train", "null"):
        y = o[o["role"] == r]; print(r, len(y), "A_h", np.percentile(y["a_rel"], [10, 50, 75, 90]).round(2))


def images(k, n):
    import dza
    IMG.mkdir(parents=True, exist_ok=True); t0 = time.time(); ids = [s for s in np.array_split(np.array(Table.read(SEL)["source_id"]), n)[k].tolist() if not (IMG / f"{s}.parquet").exists()]
    for i in range(0, len(ids), 20):
        try:
            dza.fetch("EpochImage", ids[i:i + 20], str(IMG))
        except Exception as e:  # noqa: BLE001
            print("FAILED", ids[i], repr(e)[:200], flush=True)
        print(f"shard {k}: {min(i + 20, len(ids))} of {len(ids)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    choose() if sys.argv[1] == "list" else images(int(sys.argv[2]), int(sys.argv[3]))
