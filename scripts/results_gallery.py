"""Gallery of residual maps (data - single star, data - pair) for typical detections across the rho-f plane.

    uv run scripts/results_gallery.py [--cat FULLRUN.parquet] [--root DIR] [--ids ID ...]
                                      [--redraw] [--out paper/figs/gallery.pdf]

Needs the epoch images and fit files of the full run (ROOT/images/<tile>/<sid>.parquet, ROOT/fits/<model>/<sid>_joint.ecsv),
i.e. runs where the full run lives. Without --ids it picks one source per cell (rho near 55, 95, 160 mas; f 0.05-0.12, 0.2-0.35
and 0.5-0.95): clean detections (no flag or warning) with typical data (N_tr 50-110, G 10-12.8), the one whose
q-value is closest to the median of its cell (log q; ties, e.g. at the q floor, broken by dchi2/window), so the panels
show typical, not best, cases. --ids takes nine source_ids, by rho (55, 95, 160) and f (faint to bright). The chosen ids go to OUT with .txt.
A second figure (--breakdown-out) shows where the method breaks down: rows near-equal (f >= 0.6, rho 40-150), faint
(f < 0.1, rho 60-200) and near the floor (rho < 40, f >= 0.1); columns strong (q < 1e-3), marginal (0.01 <= q < 0.03)
and not detected (q >= 0.1, class null), each the typical source of its cell with the same quality cuts.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from lsf import match_fits  # noqa: E402
from pair_residuals import maps  # noqa: E402
from paths import CATALOGUE, FITS  # noqa: E402
from site_plots import LIBRARIES  # noqa: E402
from qvalue import bad_windows  # noqa: E402

TW = 6.69
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6})
RHOS = (55, 95, 160)
FS = ((0.05, 0.12), (0.2, 0.35), (0.5, 0.95))
FNAMES = ("faint companion", "intermediate", "bright companion")



def fits_dir(row):
    """the fit the catalogue chose: wide-seed refit where ingest --wide adopted it (column wide)"""
    return "fits_wide" if row.model in str(getattr(row, "wide", "") or "").split(",") else "fits"

ARCHIVE = "data/fits_v2_default.tar.zst"  # neon.py pack


def quality(cat):
    """clean fits with typical data: no flag, 50-110 transits, 10 <= G <= 12.8"""
    c = cat[(cat["status"] == "ok") & (cat["flag"].fillna("") == "")
            & cat["n_tr"].between(50, 110) & cat["g"].between(10, 12.8) & ~bad_windows(cat)].copy()
    c["lq"] = np.log10(c["q"].clip(lower=1e-6))
    return c


def typical(cell, root, label):
    """the source closest to the cell's median log q (ties broken by dchi2/window) that has images"""
    key = (np.abs(cell["lq"] - cell["lq"].median()).round(3), np.abs(cell["dchi2_win"] - cell["dchi2_win"].median()))
    cell = cell.iloc[np.lexsort((key[1].to_numpy(), key[0].to_numpy()))]
    if not len(cell):
        raise SystemExit(f"no source for {label}")
    return int(cell["source_id"].iloc[0])


def bring(rows, root):
    """images from our mirror, and the fits from the archive of the server, for the few stars shown"""
    from full_run import from_mirror
    missing = []
    for row in rows.itertuples():
        if from_mirror(row.tile, [row.source_id], root / "images" / row.tile):
            raise SystemExit(f"no image of {row.source_id}")
        fit = root / fits_dir(row) / row.model / f"{row.source_id}_joint.ecsv"
        if not fit.exists():
            missing.append(str(fit))
    if missing:
        subprocess.run(["tar", "-xf", ARCHIVE, *missing], check=True)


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
    cells = []
    for rl, rsel in BREAK_ROWS:
        for cl, csel in BREAK_COLS:
            x = c[rsel(c) & csel(c)]
            if not len(x) and cl == "not detected":  # no nearly equal pair with q >= 0.1 is left in v2
                x = c[rsel(c) & (c["cls"] == "null")]
            cells.append(typical(x, root, f"{rl}, {cl}"))
    return cells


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
    """Two touching maps per source (single star | pair). Each source is scaled by its own range, printed in its title, so that one
    colour bar serves all."""
    bring(rows, root)
    nrow = int(np.ceil(len(rows) / ncols))
    small = ncols > 2   # three sources per row: smaller lettering
    top, bottom, left, right = 0.55 if col_titles else 0.41, 0.36, 0.62 if row_titles else 0.45, 0.47    # margins [in]
    h, vgap, hgap = 1.72, 0.43, 0.1
    H = top + bottom + nrow * h + (nrow - 1) * vgap
    w = (TW - left - right - (ncols - 1) * hgap) / ncols / 2
    fig = plt.figure(figsize=(TW, H))
    cmap = matplotlib.colormaps["RdBu_r"].copy(); cmap.set_bad("0.9")
    for i, row in enumerate(rows.itertuples()):
        r, c = divmod(i, ncols)
        m = compute(row, root)
        S, xb = rebin(m["single"], m["theta"], m["mid"]); P, _ = rebin(m["pair"], m["theta"], m["mid"])
        v = np.nanpercentile(np.abs(S), 98)
        x0, y0 = left + c * (2 * w + hgap), H - top - (r + 1) * h - r * vgap
        for k, (M, lab) in enumerate(((S, "single star"), (P, "pair"))):
            ax = fig.add_axes([(x0 + k * w) / TW, y0 / H, w / TW, h / H])
            im = ax.imshow(M / v, aspect="auto", origin="lower", cmap=cmap, vmin=-1, vmax=1,
                           extent=[xb[0], xb[-1], 0, 360], interpolation="nearest", rasterized=True)
            ax.set_xlim(-300, 300); ax.set_xticks([-200, 0, 200])
            ax.set_yticks([0, 90, 180, 270, 360])
            ax.tick_params(labelbottom=r == nrow - 1, labelleft=c == 0 and k == 0, left=k == 0, length=2.5)
            ax.set_title(lab, fontsize=5.6 if small else 6.8, pad=1.5, color="0.3")
            if c == 0 and k == 0:
                ax.set_ylabel(("" if not row_titles else row_titles[r] + "\n") + "scan angle [deg]", labelpad=2)
        xm = (x0 + w) / TW
        q = f", $q$ = {row.q:.1g}" if small else ""
        fig.text(xm, (y0 + h + 0.12) / H, f"{row.source_id}\n$\\rho$ = {row.rho:.0f} mas, $f$ = {row.f:.{2 if row.f >= 0.01 else 3}f}{q}, $\\pm${100 * v:.1f} %",
                 ha="center", va="bottom", fontsize=5.6 if small else 6.8, linespacing=1.3)
        if r == nrow - 1:
            fig.text(xm, 0.03 / H, "AL offset [mas]", ha="center", va="bottom", fontsize=7)
        if col_titles and r == 0:
            fig.text(xm, (H - 0.02) / H, col_titles[c], ha="center", va="top", fontsize=7.5, weight="bold")
        print(row.source_id, f"G={row.g:.2f} rho={row.rho:.1f} f={row.f:.3f} q={row.q:.3g} N_tr={row.n_tr} range={v:.4f} "
              f"chi2 single/pair {m['chi2_single']:.0f}/{m['chi2_pair']:.0f}")
    body = nrow * h + (nrow - 1) * vgap
    cb = fig.colorbar(im, cax=fig.add_axes([(TW - right + 0.08) / TW, (bottom + 0.2 * body) / H, 0.09 / TW, 0.6 * body / H]), ticks=[-1, 0, 1])
    cb.ax.tick_params(labelsize=6, length=2, pad=1); cb.set_label("residual / range of the source", fontsize=6.5, labelpad=-3)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default=f"{CATALOGUE}/fullrun.parquet")
    ap.add_argument("--root", default=FITS)
    ap.add_argument("--ids", type=int, nargs=len(RHOS) * len(FS))
    ap.add_argument("--out", default="paper/figs/gallery.pdf")
    ap.add_argument("--breakdown-out", default="paper/figs/gallery_breakdown.pdf")
    ap.add_argument("--redraw", action="store_true", help="keep the sources listed next to the figures (.txt) instead of picking again")
    a = ap.parse_args()
    match_fits(Path(a.root) / "fits")
    root = Path(a.root)
    cat = pd.read_parquet(a.cat)
    listed = lambda f: [int(x) for x in Path(f).with_suffix(".txt").read_text().split()]
    ids = a.ids or (listed(a.out) if a.redraw else pick(cat, root))
    draw(cat.set_index("source_id").loc[ids].reset_index(), root, len(FS), a.out,
         col_titles=FNAMES, row_titles=[f"$\\rho \\approx$ {r} mas" for r in RHOS])
    Path(a.out).with_suffix(".txt").write_text("\n".join(str(i) for i in ids) + "\n")
    print(f"wrote {a.out}")
    bids = listed(a.breakdown_out) if a.redraw else pick_breakdown(cat, root)
    draw(cat.set_index("source_id").loc[bids].reset_index(), root, 3, a.breakdown_out,
         col_titles=[c for c, _ in BREAK_COLS], row_titles=[r for r, _ in BREAK_ROWS])
    Path(a.breakdown_out).with_suffix(".txt").write_text("\n".join(str(i) for i in bids) + "\n")
    print(f"wrote {a.breakdown_out}")


if __name__ == "__main__":
    main()
