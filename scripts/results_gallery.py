"""Gallery of residual maps (data - single star, data - pair) for typical detections across the rho-f plane.

    uv run scripts/results_gallery.py [--cat data/catalogue/fullrun.parquet] [--root data/fullrun] [--ids ID ...]
                                      [--out paper/figs/gallery.pdf]

Needs the epoch images and fit files of the full run (ROOT/images/<tile>/<sid>.parquet, ROOT/fits/<model>/<sid>_joint.ecsv),
i.e. runs where the full run lives. Without --ids it picks one source per cell (rho near 55, 95, 160 mas; faint f 0.05-0.12
and bright f 0.5-0.95): clean detections (no flag or warning) with typical data (N_tr 50-110, G 10-12.8), the one whose
q-value is closest to the median of its cell (log q; ties, e.g. at the q floor, broken by dchi2/window), so the panels
show typical, not best, cases. --ids takes six source_ids in the order faint/bright for rho = 55, 95, 160. The chosen ids go to OUT with .txt.
A second figure (--breakdown-out) shows where the method breaks down: rows near-equal (f >= 0.6, rho 40-150), faint
(f < 0.1, rho 60-200) and near the floor (rho < 40, f >= 0.1); columns strong (q < 1e-3), marginal (0.01 <= q < 0.03)
and not detected (q >= 0.1, class null), each the typical source of its cell with the same quality cuts.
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

def quality(cat):
    """clean fits with typical data: no flag, 50-110 transits, 10 <= G <= 12.8"""
    c = cat[(cat["status"] == "ok") & (cat["flag"].fillna("") == "")
            & cat["n_tr"].between(50, 110) & cat["g"].between(10, 12.8)].copy()
    c["lq"] = np.log10(c["q"].clip(lower=1e-6))
    return c


def typical(cell, root, label):
    """the source closest to the cell's median log q (ties broken by dchi2/window) that has images"""
    key = (np.abs(cell["lq"] - cell["lq"].median()).round(3), np.abs(cell["dchi2_win"] - cell["dchi2_win"].median()))
    cell = cell.iloc[np.lexsort((key[1].to_numpy(), key[0].to_numpy()))]
    have = [row.source_id for row in cell.itertuples() if (root / "images" / row.tile / f"{row.source_id}.parquet").exists()]
    if not have:
        raise SystemExit(f"no source with images for {label}")
    return int(have[0])


def pick(cat, root):
    c = quality(cat)
    c = c[(c["cls"] == "pair") & (c["warn"].fillna("") == "")]
    return [typical(c[c["rho"].between(0.9 * r, 1.1 * r) & c["f"].between(flo, fhi)], root, f"rho~{r}, f {flo}-{fhi}")
            for r in RHOS for flo, fhi in FS]


# where the method breaks down: rows near-equal / faint / near the floor, columns strong / marginal / not detected
BREAK_ROWS = (("near-equal", lambda c: (c["f"] >= 0.6) & c["rho"].between(40, 150)),
              ("faint companion", lambda c: (c["f"] < 0.1) & c["rho"].between(60, 200)),
              ("near the floor", lambda c: (c["rho"] < 40) & (c["f"] >= 0.1)))
BREAK_COLS = (("strong", lambda c: c["detected"] & (c["q"] < 1e-3)),
              ("marginal", lambda c: c["detected"] & (c["q"] >= 0.01) & (c["q"] < 0.03)),
              ("not detected", lambda c: (c["cls"] == "null") & (c["q"] >= 0.1)))


def pick_breakdown(cat, root):
    c = quality(cat)
    c = c[(c["warn"].fillna("") == "")]
    return [typical(c[rsel(c) & csel(c)], root, f"{rl}, {cl}") for rl, rsel in BREAK_ROWS for cl, csel in BREAK_COLS]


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


def draw(rows, root, ncols, out, col_titles=None, row_titles=None):
    nrow = int(np.ceil(len(rows) / ncols))
    fig, axs = plt.subplots(nrow, 2 * ncols, figsize=(TW, 2.13 * nrow + (0.25 if col_titles else 0)), sharex=True,
                            layout="constrained", squeeze=False)
    cmap = matplotlib.colormaps["RdBu_r"].copy(); cmap.set_bad("0.9")
    small = ncols > 2
    for i, row in enumerate(rows.itertuples()):
        m = compute(row, root)
        S, xb = rebin(m["single"], m["theta"], m["mid"]); P, _ = rebin(m["pair"], m["theta"], m["mid"])
        v = np.nanpercentile(np.abs(S), 98)
        ax_s, ax_p = axs[i // ncols, 2 * (i % ncols)], axs[i // ncols, 2 * (i % ncols) + 1]
        for ax, M in ((ax_s, S), (ax_p, P)):
            im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap, vmin=-v, vmax=v,
                           extent=[xb[0], xb[-1], 0, 360], interpolation="nearest", rasterized=True)
            ax.set_xlim(-300, 300)
        ax_s.set_yticks([0, 90, 180, 270, 360], None if i % ncols == 0 else [])
        ax_p.set_yticks([0, 90, 180, 270, 360], [])
        if small:  # three sources per row: shorter titles
            ax_s.set_title(f"{row.source_id}\nsingle", fontsize=4.8)
            ax_p.set_title(f"{row.rho:.0f} mas, f = {row.f:.2f}\nq = {row.q:.1g}, pair", fontsize=4.8)
        else:
            ax_s.set_title(f"{row.source_id}\nsingle star", fontsize=6.5)
            ax_p.set_title(f"$\\rho$ = {row.rho:.0f} mas, $f$ = {row.f:.2f}\npair model", fontsize=6.5)
        cb = fig.colorbar(im, ax=ax_p, pad=0.02, fraction=0.08)
        cb.ax.tick_params(labelsize=5)
        print(row.source_id, f"G={row.g:.2f} rho={row.rho:.1f} f={row.f:.3f} q={row.q:.3g} N_tr={row.n_tr} "
              f"chi2 single/pair {m['chi2_single']:.0f}/{m['chi2_pair']:.0f}")
    for ax in axs[-1]:
        ax.set_xlabel("AL offset [mas]", fontsize=6 if small else 7)
        if small:
            ax.set_xticks([-200, 0, 200])
    for k, ax in enumerate(axs[:, 0]):
        ax.set_ylabel(("" if not row_titles else row_titles[k] + "\n") + "scan angle [deg]")
    if col_titles:
        for k, t in enumerate(col_titles):
            axs[0, 2 * k].annotate(t, (1.0, 1.0), xycoords="axes fraction", xytext=(0, 18), textcoords="offset points",
                                   ha="center", va="bottom", fontsize=7.5, weight="bold")
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="data/catalogue/fullrun.parquet")
    ap.add_argument("--root", default="data/fullrun")
    ap.add_argument("--ids", type=int, nargs=6)
    ap.add_argument("--out", default="paper/figs/gallery.pdf")
    ap.add_argument("--breakdown-out", default="paper/figs/gallery_breakdown.pdf")
    a = ap.parse_args()
    root = Path(a.root)
    cat = pd.read_parquet(a.cat)
    ids = a.ids or pick(cat, root)
    draw(cat.set_index("source_id").loc[ids].reset_index(), root, 2, a.out)
    Path(a.out).with_suffix(".txt").write_text("\n".join(str(i) for i in ids) + "\n")
    print(f"wrote {a.out}")
    bids = pick_breakdown(cat, root)
    draw(cat.set_index("source_id").loc[bids].reset_index(), root, 3, a.breakdown_out,
         col_titles=[c for c, _ in BREAK_COLS], row_titles=[r for r, _ in BREAK_ROWS])
    Path(a.breakdown_out).with_suffix(".txt").write_text("\n".join(str(i) for i in bids) + "\n")
    print(f"wrote {a.breakdown_out}")


if __name__ == "__main__":
    main()
