"""Magnitude differences of the DR4 pairs of resolved_calib that do not rely on the DR4 magnitude of the brighter star.

    uv run scripts/resolved_light.py [-j 4]     # -> data/lsf_v2/resolved_light.ecsv

At 160-250 mas the DR4 magnitude of the brighter star often contains the light of both stars, in all transits or in some (the epoch photometry of 4322139737341949568 has two groups,
at the magnitude of the pair and at that of the brighter star). The windows give the light of the pair without a fit: median flux of the windows, with the zero point of 150 single stars.
dg_total = magnitude difference from this light and the DR4 magnitude of the fainter star. blended: that star contains both as well (dg_total far below the fitted difference or undefined).
The paper compares the fits with the raw G of DR4 instead (blended_g.py), which leaves out blended transits; the total light tests it.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import lsf  # noqa: E402
import lsf_v2_eval as E  # noqa: E402
from blended_g import OUT as RAW  # noqa: E402
from lsf_v2_release import exposure  # noqa: E402
from window_quality import ZP  # noqa: E402

OUT = E.ROOT / "data/lsf_v2/resolved_light.ecsv"
BLENDED = 0.3  # mag


def light(job):
    path, g = job
    return ZP - 2.5 * np.log10(np.median([1e6 * w["Q"] / exposure(w["gate"]) for w in lsf.read_windows(str(path), g=g)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("-j", type=int, default=4)
    a = ap.parse_args()
    s = E.sample()
    s = s[(s.bp_rp < 1.7) & s.g.between(7, 12.9)]
    s = s.iloc[np.random.default_rng(1).choice(len(s), 150, replace=False)]
    m = Table.read(E.ROOT / "selections/resolved_calib.ecsv").filled(0).to_pandas()
    epoch = E.ROOT / "data/epoch_image"
    with Pool(a.j) as p:
        z = np.array(p.map(light, [(epoch / f"nulls_v2/{i}.parquet", float(g)) for i, g in zip(s.source_id, s.g)])) - s.g.to_numpy(float)
        total = np.array(p.map(light, [(epoch / f"resolved_calib/images/{i}.parquet", float(g)) for i, g in zip(m.target, m.g)])) - np.median(z)
    print(f"zero point from {len(z)} single stars: {np.median(z):+.3f}, scatter {1.4826 * np.median(np.abs(z - np.median(z))):.3f} mag")
    t = E.load("resolved")
    fit = -2.5 * np.log10(t[t.v == "gvr"].set_index("name").f.astype(float)).loc[m.target.astype(str)].to_numpy()
    bright, faint = np.minimum(m.g1, m.g2).to_numpy(float), np.maximum(m.g1, m.g2).to_numpy(float)
    dg4 = faint - bright
    both = -2.5 * np.log10(10 ** (-0.4 * bright) + 10 ** (-0.4 * faint))
    offset = np.median((total - both)[np.abs(fit - dg4) < 0.05])  # light outside the photometric windows of DR4
    total -= offset
    f2 = 10 ** (-0.4 * (faint - total))
    with np.errstate(invalid="ignore", divide="ignore"):
        dg = -2.5 * np.log10(np.where(f2 < 1, f2 / (1 - f2), np.nan))
    blended = ~(dg > fit - BLENDED)
    Table(dict(target=m.target, g_total=total, g_bright=bright, g_faint=faint, dg_dr4=dg4, dg_total=dg, blended=blended)).write(OUT, overwrite=True)
    k = ~blended
    rms = lambda v: np.sqrt(np.mean(v**2))
    alone = np.abs(total - bright) < 0.04
    print(f"offset {offset:+.3f}; brighter star of DR4 = light of the pair (0.04 mag, dG < 2.5): {(alone & (fit < 2.5)).sum()}, DR4 off by > 0.1 mag from the fit: {(np.abs(fit - dg4) > 0.1).sum()} of {len(m)}, no clean magnitude: {blended.sum()}")
    g = Table.read(RAW / "raw71.ecsv").to_pandas().set_index("source_id").raw_g_mean_mag.astype(float)
    d = total + offset + 2.5 * np.log10(sum(10 ** (-0.4 * g.loc[m[c]].to_numpy()) for c in ("source_id", "source_id_secondary")))
    print(f"total light minus the sum of the raw fluxes, {len(d)} pairs: median {np.median(d):+.3f}, scatter {1.4826 * np.median(np.abs(d - np.median(d))):.3f}, largest from the median {np.abs(d - np.median(d)).max():.3f} mag")
    print(f"fit against dg_total ({k.sum()} pairs): rms {rms((fit - dg)[k]):.3f}, largest {np.abs((fit - dg)[k]).max():.2f}; against DR4: rms {rms((fit - dg4)[k]):.3f}")


if __name__ == "__main__":
    main()
