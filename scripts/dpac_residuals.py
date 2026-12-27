"""Residuals of single stars with our LSF against the DR4 residual images (Harrison+2026), on the same pixel grid.

    uv run scripts/dpac_residuals.py [--redraw]       # needs data/dpac_check/{stars.csv,images,dza} -> data/dpac_check/*.csv, paper/figs/dpac_residuals.pdf

DR4 residual images are drizzled stacks of the 2-D windows minus the DPAC PSF. We drizzle the along-scan residuals of our LSF in the same way,
spread across scan like the light in each window, because our LSF does not describe the across-scan profile. Errors of an across-scan model are
therefore in the DR4 images but not in ours. Columns: v1 LSF (lsf/), and v2 (lsf_v2.py, variant V2_VARIANT) from the fold that leaves the star out.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
import lsf_v2 as V  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "dpac_check"
LINES = {0: 4500, 12: 2900, 11: 2048, 10: 1024, 9: 512, 8: 256, 7: 128, 6: 64, 5: 32, 4: 16}
TDI = 0.9828e-3  # s
AL, AC, PX, N = 58.9, 177.0, 30.0, 102  # mas; the DR4 residual images have 102 x 102 pixels of 30 mas
RINGS = ((0, 150), (150, 400), (400, 700))
B1870 = 5947703426287548288
R = np.hypot(*np.meshgrid(*[(np.arange(N) - N / 2 + 0.5) * PX] * 2))
KINDS = ("dpac", "v1", "v2", "noise")
VARIANT = os.environ.get("V2_VARIANT", "gvrc")


def windows(r):
    """2-D windows with the position, flux and AL residuals for the v1 and the v2 LSF."""
    lib = "bright" if r["g"] < 11 else "faint"
    v2 = V.V2(lib, VARIANT, r["fold"])
    v1 = V._cached(V.TDIR[lib])
    x18, off, wins = AL * np.arange(18.0), np.arange(-60, 60.5, 1.0), []
    for t in pq.read_table(D / "images" / f"{r['source_id']}.parquet").to_pylist():
        tid = int(t["transit_id"])
        if t["g_class"] > 1 or L.transit_rev(tid) < L.REV_MIN:
            continue
        nal, nac = (np.nan_to_num(L.arr(t[k])).astype(int) for k in ("n_samp_al", "n_samp_ac"))
        th, gates, flat, k = L.arr(t["scan_pos_angle"]), L.arr(t["gates"]), L.arr(t["af19_samples"]), 0
        for i in range(1, 10):
            n = nal[i] * nac[i]
            if n == 0:
                continue
            w, k = flat[k:k + n].reshape(nal[i], nac[i]), k + n
            if i == 1 or w.shape != (18, 12) or int(gates[i]) & 0xF0 or not np.isfinite(w).all() or not np.isfinite(th[i]):
                continue
            p = w.sum(1)
            if 2 <= p.argmax() <= 15 and 0 < p.sum() < 3e6:
                gate = int(gates[i]) & 15
                wins.append((w, th[i], dict(fov=1 + ((tid >> 15) & 3), row=int(t["ccd_row"]), strip=i, gate=gate, year=L.transit_year(tid), bp_rp=r["bp_rp"],
                                            t=LINES.get(gate, 4500) * TDI)))
    if not wins:
        return
    rate = np.median([w.sum() / m["t"] for w, _, m in wins])
    for w, th, m in wins:
        m["Q"], p = min(rate * m["t"] / 1e6, V.QMAX), w.sum(1)
        j, F = int(p.argmax()), p.sum()
        s, res = L.sig(p, F), []
        for f in (V._get(v1, m), v2(m)):
            M = f(x18 - x18[j] - off[:, None]) / s
            a = (M * p / s).sum(1) / (M * M).sum(1)
            chi = ((p / s - a[:, None] * M) ** 2).sum(1)
            b = int(chi.argmin())
            res.append((off[b], a[b], p - a[b] * M[b] * s, chi[b] / 16))
        if res[0][3] > 25:
            continue
        ay = w.sum(0) / F
        c = ay > 0.03
        y = AC * np.arange(12.0)
        yield dict(x=x18 - x18[j] - res[-1][0], y=y - (ay * y)[c].sum() / ay[c].sum(), th=np.radians(th), t=m["t"],
                   F=res[-1][1], res=[q[2] for q in res], ay=np.clip(ay, 0, None) / np.clip(ay, 0, None).sum(), w=w)


def residual_image(sid):
    """Flux [e/s] and number of samples, from the DZA parquet (scripts/dza.py) or the ESA FITS file."""
    f = D / "dza" / f"{sid}.parquet"
    if f.exists():
        t = pq.read_table(f).to_pylist()[0]
        return np.array(t["flux_map"], float), np.array(t["n_obs_map"])
    with fits.open(D / "residual" / f"{sid}.fits") as h:
        return h["FLUX_MAP"].data.astype(float), h["N_OBS_MAP"].data.astype(int)


def one(r):
    rng = np.random.default_rng(1)
    ox, oy = ((np.arange(4) + 0.5) / 4 - 0.5) * AL, ((np.arange(8) + 0.5) / 8 - 0.5) * AC
    num, den, cnt, rate = np.zeros((3, N * N)), np.zeros(N * N), np.zeros(N * N), []
    for w in windows(r):
        X, Y = (w["x"][:, None] + ox).ravel()[:, None], (w["y"][:, None] + oy).ravel()[None]
        s, c = np.sin(w["th"]), np.cos(w["th"])
        i, j = np.floor((X * s - Y * c) / PX + N / 2).astype(int), np.floor((X * c + Y * s) / PX + N / 2).astype(int)
        ok = ((i >= 0) & (i < N) & (j >= 0) & (j < N)).ravel()
        q = (j * N + i).ravel()[ok]
        u = np.bincount(q, minlength=N * N)
        den += u * w["t"]
        cnt += u > 0
        rate.append(w["F"] / w["t"])
        maps = [e[:, None] * w["ay"] for e in w["res"]] + [rng.normal(size=(18, 12)) * np.sqrt(np.clip(w["w"], 0, None) + 25 / 12)]
        for z, m in zip(num, maps):
            z += np.bincount(q, weights=np.repeat(np.repeat(m, 4, 0), 8, 1).ravel()[ok], minlength=N * N) * PX * PX / (AL * AC)
    if len(rate) < 50:
        return None
    F = np.median(rate)
    dp, nobs = residual_image(r["source_id"])
    dp /= F
    with np.errstate(all="ignore"):
        m = dict(zip(KINDS, [dp, *(num / den / F).reshape(3, N, N)]))
    ok = np.isfinite(dp) & (nobs > 20) & (cnt.reshape(N, N) > 20)
    out = dict(r, n=len(rate), n_corr=np.corrcoef(nobs[ok], cnt.reshape(N, N)[ok])[0, 1])
    for lo, hi in RINGS:
        z = ok & (R >= lo) & (R < hi)
        out |= {f"{k}_{lo}": 1e5 * np.sqrt(np.mean(m[k][z] ** 2)) for k in KINDS}
    return out, {k: np.where(ok, 1e5 * v, np.nan).astype("float32") for k, v in m.items()}


def figure(t, maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "pdf.fonttype": 42})
    bins = [b for b in t.bin.unique() if b != "B 1870"] + ["B 1870"]
    rows = (("dpac", "DR4 image"), ("v2", "this work"))
    f, ax = plt.subplots(2, len(bins), figsize=(6.69, 2.2), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.05, hspace=0.05))
    for a, b in zip(ax.T, bins):
        g = t[t.bin == b]
        cols = [f"{k}_{lo}" for k in ("dpac", "v2") for lo, _ in RINGS[:2]]
        # the star closest to the median of its bin in all columns
        i = g.index[(np.log(g[cols] / g[cols].median()) ** 2).sum(axis=1).argmin()]
        v = 100 if b == "B 1870" else 8
        for q, (k, lab) in zip(a, rows):
            h = q.imshow(maps[i][k], origin="lower", extent=[-1.53, 1.53] * 2, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
            if b != "B 1870":
                bar = h
            q.set(xlim=(0.65, -0.65), ylim=(-0.65, 0.65), xticks=[0.5, 0, -0.5], yticks=[-0.5, 0, 0.5])
            q.tick_params(length=2, labelsize=6)
        a[0].set_title(f"B 1870 ($\\pm${v})" if b == "B 1870" else f"{t.bp_rp[i]:.1f}", pad=3)
    ax[0, 0].text(-0.05, 1.045, r"$G_\mathrm{BP}-G_\mathrm{RP}=$", transform=ax[0, 0].transAxes, ha="right")
    for q, (_, lab) in zip(ax[:, 0], rows):
        q.set_ylabel(lab)
        q.yaxis.set_label_coords(-0.42, 0.5)
    ax[1, 0].text(-0.68, 1.02, r"$\Delta\delta$ [arcsec]", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="center")
    f.supxlabel(r"$\Delta\alpha^*$ [arcsec]", fontsize=7, x=0.45, y=-0.02)
    c = f.colorbar(bar, ax=ax, shrink=0.6, pad=0.015, aspect=30)
    c.set_label(r"$10^{-5}$ of the stellar flux per pixel")
    c.ax.tick_params(length=2, labelsize=6)
    f.savefig(ROOT / "paper" / "figs" / "dpac_residuals.pdf", bbox_inches="tight")
    f.savefig(D / "dpac_residuals.png", dpi=170, bbox_inches="tight")


def main():
    os.nice(10)
    s = pd.concat([V.singles(), V.singles(red=True)]).to_dict("records") + [dict(source_id=B1870, g=8.36, bp_rp=0.6266, bin="B 1870", fold="all")]
    s = [r for r in s if (D / "images" / f"{r['source_id']}.parquet").exists() 
         and any((D / d / f"{r['source_id']}.{e}").exists() for d, e in (("dza", "parquet"), ("residual", "fits")))]
    with Pool(int(os.environ.get("WORKERS", "3"))) as p:
        o = [x for x in p.imap(one, s) if x]
    t, maps = pd.DataFrame([x[0] for x in o]), [x[1] for x in o]
    t["order"] = t.bin.map({b: i for i, b in enumerate(("0.5-0.8", "0.9-1.3", "1.8-2.3", "2.7-4", "4-7", "B 1870"))})
    t = t.sort_values("order", kind="stable")
    t.to_csv(D / "residuals.csv", index=False, float_format="%.5g")
    c = [f"{k}_{lo}" for lo, _ in RINGS for k in KINDS]
    g = t.groupby("bin", sort=False)
    print("rms in 1e-5 of the stellar flux per 30-mas pixel, medians over stars; geometry check n_corr min", t.n_corr.min().round(3))
    print(pd.concat([g.size().rename("n"), g[c].median().round(2)], axis=1).T.to_string())
    for q in (0.16, 0.84):
        print(f"quantile {q}\n", g[[x for x in c if not x.startswith("noise")]].quantile(q).round(2).T.to_string())
    pd.to_pickle((t, dict(enumerate(maps))), D / "maps.pkl")
    figure(t, dict(enumerate(maps)))


if __name__ == "__main__":
    if "--redraw" in sys.argv:
        figure(*pd.read_pickle(D / "maps.pkl"))
    else:
        main()
