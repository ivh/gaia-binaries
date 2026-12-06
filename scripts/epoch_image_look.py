"""Quick look at DR4 epoch_image windows (2-D windows, g_class 0/1).

    uv run scripts/epoch_image_look.py data/epoch_image/<source_id>.csv [--title T]
        [--lsf-from single_star.csv] [--companion DRA DDEC]   (offset in mas, companion - target)

Writes <csv>_windows.png (one transit, all AF CCDs) and <csv>_profiles.png
(AC-collapsed AL profiles of every transit, ordered by scan angle).
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table


def arr(cell, dtype=float):
    s = str(cell).strip("()")
    if not s or s == "--":
        return np.array([], dtype=dtype)
    return np.array([float(x) if x.strip() not in ("", "null", "NaN") else np.nan for x in s.split(",")])


def windows(row):
    """List of (ccd_index, samples[n_al, n_ac], al0, dal) for AF1..AF9 (index 1..9)."""
    nal, nac = arr(row["n_samp_al"]).astype(int), arr(row["n_samp_ac"]).astype(int)
    al0, dal = arr(row["sample_pos_al"]), arr(row["sample_size_al"])
    flat = arr(row["af19_samples"])
    out, k = [], 0
    for i in range(1, 10):
        n = nal[i] * nac[i]
        if n == 0:
            continue
        # 2D windows: per TDI line, samples in increasing AC order
        out.append((i, flat[k:k + n].reshape(nal[i], nac[i]), al0[i], dal[i]))
        k += n
    return out


ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--title"); ap.add_argument("--lsf-from")
ap.add_argument("--companion", nargs=2, type=float, metavar=("DRA", "DDEC"))
ap.add_argument("--orb6", help="ORB6 name in data/orb6_close_2017.ecsv; companion track from the orbit")
args = ap.parse_args()
fn, title = args.csv, args.title or args.csv


def transit_year(tid):
    # OBMT from transit_id, anchored at OBMT 1078.3795 rev = 2014-07-25 10:30 (start of
    # nominal ops), 4 rev/day; OBMT-TCB drift is far below what orbital motion cares about
    rev = 204800 * ((int(tid) >> 17) & 0x000003FFFFFFFFFF) / 21600e9
    return 2010.0 + (1666.4375 + (rev - 1078.3795) / 4) / 365.25


def load(fn):
    t = Table.read(fn, format="ascii.csv")
    t = t[np.asarray(t["g_class"]) <= 1]  # 2-D windows only
    with np.errstate(all="ignore"):
        # full 0-360: folding mod 180 merges forward/backward scans, which flips the AL sign
        theta = np.array([np.nanmean(arr(r["scan_pos_angle"])[1:]) for r in t]) % 360
    return t[np.isfinite(theta)], theta[np.isfinite(theta)]


t, theta = load(fn)
print(f"{len(t)} transits with 2-D windows")

# --- one transit, all AF CCDs
r = t[len(t) // 2]
ws = windows(r)
fig, axs = plt.subplots(1, len(ws), figsize=(2 * len(ws), 4.2))
for ax, (i, w, a0, da) in zip(axs, ws):
    ax.imshow(np.arcsinh(np.clip(w, 0, None) / 200), origin="lower", aspect=da / 176.8,
              cmap="magma", interpolation="nearest")
    ax.set_title(f"AF{i}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
axs[0].set_ylabel("AL (TDI lines, 58.9 mas)")
fig.suptitle(f"{title} — transit {r['transit_id']}, scan angle {theta[len(t)//2]:.0f}°  (asinh stretch; AC pixel 177 mas)")
fig.tight_layout(); fig.savefig(fn.replace(".csv", "_windows.png"), dpi=110)

# --- AL profiles: collapse AC, combine AF2..AF9 on a common AL grid centred on the flux centroid
def peak(x, p, da):
    """Log-parabola through the 3 brightest samples. A flux-weighted centroid is biased by
    up to ~20 mas here, because the 18-sample window truncates the wings asymmetrically."""
    j = int(np.nanargmax(p))
    if j < 1 or j > len(p) - 2:
        return np.nan
    with np.errstate(all="ignore"):
        y0, y1, y2 = np.log(np.clip(p[j - 1:j + 2], 1, None))
        return x[j] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * da


grid = np.arange(-600, 601, 10.0)


def profiles(t, theta):
    prof, th, pts = [], [], []
    yr.clear()
    for r, thv in zip(t, theta):
        acc = []
        for i, w, a0, da in windows(r):
            if i == 1:
                continue
            p = np.nansum(w, axis=1)
            x = a0 + da * np.arange(len(p))
            c = peak(x, p, da)
            if not np.isfinite(c):
                continue
            acc.append(np.interp(grid, x - c, p / np.nanmax(p), left=np.nan, right=np.nan))
            pts.append((x - c, p / np.nansum(p), np.full(len(p), thv)))
        if acc:
            prof.append(np.nanmedian(acc, axis=0)); th.append(thv); yr.append(transit_year(r["transit_id"]))
    return np.array(prof), np.array(th), pts


yr = []
prof, th, pts = profiles(t, theta)
yrs = np.array(yr)
o = np.argsort(th)

fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw=dict(width_ratios=[1, 1.2]))
cm = plt.cm.twilight
for xx, yy, tt in pts:
    ax[0].plot(xx, yy, ".", ms=1.5, color=cm(tt[0] / 360), alpha=0.5)
ax[0].set_xlim(-600, 600)
ax[0].set_xlabel("AL offset from fitted peak [mas]"); ax[0].set_ylabel("sample flux / window flux")
ax[0].set_title("raw samples, AF2–9, all transits (colour = scan angle)")
# Interpolating ~2-samples-per-FWHM profiles puts the maximum at the nearest sample, so an
# interpolated "ridge" jitters by +-half a sample with sub-pixel phase. Instead build an empirical,
# oversampled LSF from all samples and show per-transit residuals from it.
ref = profiles(*load(args.lsf_from))[2] if args.lsf_from else pts
yr[:] = yrs
X = np.concatenate([q[0] for q in ref]); Y = np.concatenate([q[1] for q in ref])
edges = np.arange(-600, 605, 10.0); mid = 0.5 * (edges[1:] + edges[:-1])
idx = np.digitize(X, edges) - 1
lsf = np.array([np.nanmedian(Y[idx == k]) if np.any(idx == k) else np.nan for k in range(len(mid))])
ax[0].plot(mid, lsf, "k-", lw=1, label="LSF template" + (" (single star)" if args.lsf_from else " (self, median)")); ax[0].legend(loc="upper right", fontsize=8)
res = np.full((len(th), len(mid)), np.nan)
tr = np.array([q[2][0] for q in pts])
for k, thv in enumerate(th):
    sel = [q for q in pts if q[2][0] == thv]
    xx = np.concatenate([q[0] for q in sel]); yy = np.concatenate([q[1] for q in sel])
    rr = yy - np.interp(xx, mid, lsf)
    b = np.digitize(xx, edges) - 1
    for m in range(len(mid)):
        if np.any(b == m):
            res[k, m] = np.nanmean(rr[b == m])
v = np.nanpercentile(np.abs(res), 98)
im = ax[1].imshow(res[o], aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
                  extent=[edges[0], edges[-1], 0, len(o)], interpolation="nearest")
plt.colorbar(im, ax=ax[1], label="residual (fraction of window flux)")
ax[1].set_yticks(np.arange(len(o))[::6] + 0.5, [f"{v:.0f}°" for v in th[o][::6]])
ax[1].set_xlim(-600, 600)
ax[1].set_xlabel("AL offset from fitted peak [mas]"); ax[1].set_ylabel("transit, sorted by scan angle")
ax[1].set_title("data − LSF template")
wpred = None
if args.orb6:
    import importlib.util
    spec = importlib.util.spec_from_file_location("orb6", __file__.replace("epoch_image_look.py", "orb6.py"))
    orb6 = importlib.util.module_from_spec(spec); spec.loader.exec_module(orb6)
    ot = Table.read("data/orb6_close_2017.ecsv")
    ot = ot[[n.replace(" ", "") == args.orb6.replace(" ", "") for n in ot["name"]]][0]
    rho, pa = orb6.rho_theta({k: np.full(len(yrs), ot[k]) for k in ("P", "T0", "e", "omega", "Node", "i", "a")}, yrs)
    dra, ddec = 1000 * rho * np.sin(np.deg2rad(pa)), 1000 * rho * np.cos(np.deg2rad(pa))
    wpred = dra * np.sin(np.deg2rad(th)) + ddec * np.cos(np.deg2rad(th))
    f = 10 ** (-0.4 * (ot["v2"] - ot["v1"]))
    k = np.arange(len(o)) + 0.5
    ax[1].plot(-wpred[o] * f / (1 + f), k, "k.", ms=3, label=f"A, B predicted (ORB6, f={f:.2f})")
    ax[1].plot(wpred[o] / (1 + f), k, "k.", ms=3)
    ax[1].legend(loc="upper right", fontsize=8)
    # variance excess of the core vs template: two point sources give dvar = w^2 f/(1+f)^2
    core = np.abs(mid) < 250
    vt = np.nansum(lsf[core] * mid[core] ** 2) / np.nansum(lsf[core])
    dvar = []
    for kk, thv in enumerate(th):
        sel = [q for q in pts if q[2][0] == thv]
        xx = np.concatenate([q[0] for q in sel]); yy = np.concatenate([q[1] for q in sel])
        c = np.abs(xx) < 250
        dvar.append(np.nansum(yy[c] * xx[c] ** 2) / np.nansum(yy[c]) - vt)
    dvar = np.array(dvar); dpred = wpred ** 2 * f / (1 + f) ** 2
    fig2, a2 = plt.subplots(figsize=(5.5, 5))
    a2.plot(dpred, dvar, "o", ms=4)
    lim = [min(0, np.nanmin(dvar)), max(np.nanmax(dpred), np.nanmax(dvar))]
    a2.plot(lim, lim, "k:", lw=0.8)
    a2.set_xlabel("predicted Δσ² = w² f/(1+f)²  [mas²]"); a2.set_ylabel("measured core variance − template [mas²]")
    cc = np.corrcoef(dpred[np.isfinite(dvar)], dvar[np.isfinite(dvar)])[0, 1]
    a2.set_title(f"{title}\nr = {cc:.2f}, N = {len(dvar)}", fontsize=9)
    fig2.tight_layout(); fig2.savefig(fn.replace(".csv", "_dvar.png"), dpi=110)
    print(f"variance test: r = {cc:.2f}; rho range {1000*rho.min():.0f}-{1000*rho.max():.0f} mas, |w| max {np.nanmax(abs(wpred)):.0f} mas")
if args.companion:
    dra, ddec = args.companion
    ths = th[o]
    wpred = dra * np.sin(np.deg2rad(ths)) + ddec * np.cos(np.deg2rad(ths))
    ax[1].plot(wpred, np.arange(len(o)) + 0.5, "k.", ms=3, label="predicted companion AL offset")
    ax[1].legend(loc="upper right", fontsize=8)
fig.suptitle(title); fig.tight_layout(); fig.savefig(fn.replace(".csv", "_profiles.png"), dpi=110)
print(f"residual rms within ±300 mas: {np.nanstd(res[:, np.abs(mid) < 300]):.4f} of window flux; LSF peak {np.nanmax(lsf):.3f}")
