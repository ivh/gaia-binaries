"""Gallery of residual maps (data - single star, data - pair) for typical detections across the rho-f plane.

    uv run scripts/results_gallery.py [--cat data/catalogue/fullrun.parquet] [--root data/fullrun] [--ids ID ...]
                                      [--out paper/figs/gallery.pdf]

Needs the epoch images and fit files of the full run (ROOT/images/<tile>/<sid>.parquet, ROOT/fits/<model>/<sid>_joint.ecsv),
i.e. runs where the full run lives. Without --ids it picks one source per cell (rho near 55, 95, 160 mas; faint f 0.05-0.12
and bright f 0.5-0.95): clean detections (no flag or warning) with typical data (N_tr 50-110, G 10-12.8), the one whose
q-value is closest to the median of its cell (log q; ties, e.g. at the q floor, broken by dchi2/window), so the panels
show typical, not best, cases. --ids takes six source_ids in the order faint/bright for rho = 55, 95, 160. The chosen ids go to OUT with .txt.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from pair_residuals import maps  # noqa: E402
from site_plots import LIBRARIES  # noqa: E402

TW = 6.69
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6})
RHOS = (55, 95, 160)
FS = ((0.05, 0.12), (0.5, 0.95))



def fits_dir(row):
    """the fit the catalogue chose: wide-seed refit where ingest --wide adopted it (column wide)"""
    return "fits_wide" if row.model in str(getattr(row, "wide", "") or "").split(",") else "fits"

def pick(cat, root):
    c = cat[(cat["cls"] == "pair") & (cat["flag"].fillna("") == "") & (cat["warn"].fillna("") == "")
            & cat["n_tr"].between(50, 110) & cat["g"].between(10, 12.8)].copy()
    c["lq"] = np.log10(c["q"].clip(lower=1e-6))
    ids = []
    for r in RHOS:
        for flo, fhi in FS:
            cell = c[c["rho"].between(0.9 * r, 1.1 * r) & c["f"].between(flo, fhi)]
            key = (np.abs(cell["lq"] - cell["lq"].median()).round(3), np.abs(cell["dchi2_win"] - cell["dchi2_win"].median()))
            cell = cell.iloc[np.lexsort((key[1].to_numpy(), key[0].to_numpy()))]
            have = [row.source_id for row in cell.itertuples() if (root / "images" / row.tile / f"{row.source_id}.parquet").exists()]
            if not have:
                raise SystemExit(f"no source with images for rho~{r}, f {flo}-{fhi}")
            ids.append(int(have[0]))
    return ids


def rebin(M, theta, mid, dth=5.0, dx=20.0):
    """window x 10-mas map -> scan-angle x dx map (nan-means), so that it reads at print size."""
    tb = np.arange(0, 360 + dth, dth); xb = np.arange(-400, 400 + dx, dx)
    it = np.digitize(theta, tb) - 1; ix = np.digitize(mid, xb) - 1
    out = np.full((len(tb) - 1, len(xb) - 1), np.nan)
    for i in range(len(tb) - 1):
        rows = M[it == i]
        if len(rows):
            for j in range(len(xb) - 1):
                v = rows[:, ix == j]
                if np.isfinite(v).any():
                    out[i, j] = np.nanmean(v)
    return out, xb


def compute(row, root):
    img = root / "images" / row.tile / f"{row.source_id}.parquet"
    lib = next(lib for gmax, lib in LIBRARIES if row.g < gmax)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / img.name).symlink_to(img.resolve())
        shutil.copy(root / fits_dir(row) / row.model / f"{row.source_id}_joint.ecsv", tmp / f"{row.source_id}_joint.ecsv")
        return maps(tmp / img.name, lib)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="data/catalogue/fullrun.parquet")
    ap.add_argument("--root", default="data/fullrun")
    ap.add_argument("--ids", type=int, nargs=6)
    ap.add_argument("--out", default="paper/figs/gallery.pdf")
    a = ap.parse_args()
    root = Path(a.root)
    cat = pd.read_parquet(a.cat)
    ids = a.ids or pick(cat, root)
    rows = cat.set_index("source_id").loc[ids].reset_index()
    fig, axs = plt.subplots(3, 4, figsize=(TW, 6.4), sharex=True, layout="constrained")
    cmap = matplotlib.colormaps["RdBu_r"].copy(); cmap.set_bad("0.9")
    for i, row in enumerate(rows.itertuples()):
        m = compute(row, root)
        S, xb = rebin(m["single"], m["theta"], m["mid"]); P, _ = rebin(m["pair"], m["theta"], m["mid"])
        v = np.nanpercentile(np.abs(S), 98)
        ax_s, ax_p = axs[i // 2, 2 * (i % 2)], axs[i // 2, 2 * (i % 2) + 1]
        for ax, M in ((ax_s, S), (ax_p, P)):
            im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap, vmin=-v, vmax=v,
                           extent=[xb[0], xb[-1], 0, 360], interpolation="nearest", rasterized=True)
            ax.set_xlim(-300, 300)
        ax_s.set_yticks([0, 90, 180, 270, 360])
        ax_p.set_yticks([0, 90, 180, 270, 360], [])
        ax_s.set_title(f"{row.source_id}\nsingle star", fontsize=6.5)
        ax_p.set_title(f"$\\rho$ = {row.rho:.0f} mas, $f$ = {row.f:.2f}\npair model", fontsize=6.5)
        cb = fig.colorbar(im, ax=ax_p, pad=0.02, fraction=0.08)
        cb.ax.tick_params(labelsize=5)
        print(row.source_id, f"G={row.g:.2f} rho={row.rho:.1f} f={row.f:.3f} N_tr={row.n_tr} "
              f"chi2 single/pair {m['chi2_single']:.0f}/{m['chi2_pair']:.0f}")
    for ax in axs[-1]:
        ax.set_xlabel("AL offset [mas]")
    for ax in axs[:, 0]:
        ax.set_ylabel("scan angle [deg]")
    fig.savefig(a.out, dpi=300)
    Path(a.out).with_suffix(".txt").write_text("\n".join(str(i) for i in ids) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
