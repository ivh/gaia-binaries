"""False-discovery q-values for pair detections, evaluated near each fit, from two kinds of nulls.

    uv run scripts/qvalue.py CATALOGUE.parquet CONTROL.parquet COMPANIONS.ecsv QMAP.npz [--smooth 1.0]

Null fits do not land anywhere in (rho, f): they pile up at rho < 30 mas (LSF width changes absorbed as a close pair)
and at f < 0.06 (wing mismatch). Where the fit puts the companion is therefore evidence by itself, which a threshold
on dchi2/window alone (marginalised over the fitted location) ignores. For a target at (G, rho, f) with dchi2/window
d, the false-discovery rate of the rule "accept targets near (G, rho, f) with dchi2/window >= t" is

    FDR(t) = N_tgt(G) * S_null(G, rho, f, t) / N_null(G) / S_tgt(G, rho, f, t),

S = kernel-smoothed counts with dchi2/window >= t. This assumes that all targets are nulls (pi0 = 1), so FDR is an
upper bound, and that the nulls represent the target nulls (they have cleaner images, which biases FDR the other way). Where no null lands nearby, S_null is floored at half a null times the fraction of all nulls at this G
with dchi2/window >= t. q = min over t <= d of FDR(t) (Storey's q-value: the smallest FDR of an acceptance region that
includes the target). Bright (G < 11) and faint libraries have different noise models and are mapped separately.
Nulls below POOL_RHO: targets with a small NSS orbit (null_mask). Beyond, without those that have a confirmed third star (COMPANIONS, from
null_companions.py, or 'none') and with the low-RUWE stars of the control sample (low_ruwe_mask), which are not targets and enter only S_null and N_null.
The file also holds the map of the NSS nulls alone for all separations: detections that it does not support get the warning 'weak' (ingest.py).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

RMAX = 10.0
G_SPLIT = 11.0
# grid: G in 0.25 mag, log rho and log f in 0.05 dex, dchi2/window thresholds log-spaced
G_EDGES = {"bright": np.arange(5.0, 11.0 + 1e-9, 0.25), "faint": np.arange(11.0, 13.5 + 1e-9, 0.25)}
LR_EDGES = np.arange(np.log10(3.0), np.log10(1000.0) + 1e-9, 0.05)
LF_EDGES = np.arange(-2.3, 0.0 + 1e-9, 0.05)
T_GRID = np.geomspace(0.05, 500.0, 81)
# kernel sigmas in bins (G, log rho, log f), scaled by --smooth. The bright library has ~30x fewer nulls per G bin
# and a null distribution that hardly changes with G (old thresholds 8.3 at G 5-9, 8.2 at 9-11): smooth G over 1 mag.
SIGMA = {"bright": (4.0, 2.25, 3.0), "faint": (1.8, 2.25, 3.0)}
BAD_MAX = 0.05  # with a larger share of saturated or mixed-gate windows (column bad_frac) a star is judged only if at least
MIN_CLEAN = 100  # that many good windows are left and
BAD_NEIGHBOUR = 2000.0  # no star resolved in DR4 is closer than this [mas]: its light gives faint false companions (scripts/window_eval.py)
PSEUDO = 0.5  # nulls added at the kernel peak (times the G-wide null tail fraction, see build_map)
G_MIN = 5.6  # brighter stars are not judged: LSF errors make every single star a close pair, with gains up to 25 per window, and there are no NSS nulls
POOL_RHO = 60.0  # mas: the low-RUWE nulls count only beyond. Closer in, false pairs come from the LSF width at high A_h, which these stars do not have
LOW_RUWE, LOW_MP = 1.2, 2  # RUWE and per cent of multi-peak windows of the low-RUWE nulls
LOW_BPRP = 2.6  # redder stars give false close pairs (ingest.RED_BPRP) and are 5x more common in the control sample than in the targets


def bad_windows(cat):
    """stars excluded for their windows (scripts/saturation.py count); none where the catalogue lacks the counts"""
    if "bad_frac" not in cat:
        return np.zeros(len(cat), bool)
    bad = (cat["bad_frac"].astype(float) > BAD_MAX).to_numpy(bool, copy=True)
    if "neighbour_sep" in cat and "n_drop_gate" in cat:  # fits without the affected windows; the older ones contain them
        fine = cat["n_drop_gate"].notna() & (cat["n_win"] >= MIN_CLEAN) & ~(cat["neighbour_sep"].astype(float) < BAD_NEIGHBOUR)
        bad &= ~fine.to_numpy(bool)
    return bad


def not_judged(cat):
    return bad_windows(cat) | (cat["g"] < G_MIN).to_numpy(bool)


def null_mask(cat):
    """in-sample nulls. Deliberately independent of the detection: the runaway and red/lpv flags exist only for
    detections, so excluding flagged fits made the map depend on the previous build's rule (not reproducible from
    scratch). Fits without a single-star chi2 drop out through dchi2_win; red/lpv warnings are set for all such stars."""
    return ((cat["status"] == "ok") & cat["nss_type"].isin(["Orbital", "AstroSpectroSB1"])
            & (cat["nss_rmax"].astype(float) < RMAX)
            & ~cat["warn"].fillna("").str.contains("red|lpv") & cat["dchi2_win"].notna()).to_numpy(bool) & ~not_judged(cat)


def low_ruwe_mask(cat):
    """second kind of null, from the control sample: single by RUWE, multi-peak fraction and NSS. Unlike the NSS nulls they
    have not passed the NSS quality cuts and have no orbit that could belong to a triple, but few reach the A_h of the targets."""
    return ((cat["status"] == "ok") & (cat["ruwe"] < LOW_RUWE) & (cat["mp"] <= LOW_MP) & cat["nss_type"].isna()
            & ~(cat["bp_rp"] > LOW_BPRP) & ~cat["warn"].fillna("").str.contains("red|lpv")
            & cat["dchi2_win"].notna()).to_numpy(bool) & ~not_judged(cat)


def coords(g, rho, f):
    lr = np.log10(np.clip(np.asarray(rho, float), 10 ** LR_EDGES[0], 10 ** LR_EDGES[-1] * 0.999))
    lf = np.log10(np.clip(np.asarray(f, float), 10 ** LF_EDGES[0], 0.999))
    return np.asarray(g, float), lr, lf


def tail_hist(g, lr, lf, d, ge):
    """counts per (G, lr, lf) cell with d >= T_GRID[k], shape (nG, nR, nF, nT)."""
    H, _ = np.histogramdd(np.c_[g, lr, lf, np.clip(d, -1, T_GRID[-1] * 2)],
                          bins=[ge, LR_EDGES, LF_EDGES, np.r_[-np.inf, T_GRID, np.inf]])
    return np.cumsum(H[..., ::-1], axis=-1)[..., ::-1][..., 1:]  # [k] = count with d >= T_GRID[k]


def build_map(g, lr, lf, d, nulls, ge, sigma, smooth=1.0):
    """nulls: (g, lr, lf, d) of the null stars"""
    g0, lr0, lf0, d0 = nulls
    sig = tuple(s * smooth for s in sigma) + (0,)
    S1 = gaussian_filter(tail_hist(g, lr, lf, d, ge), sig, mode="nearest")
    S0 = gaussian_filter(tail_hist(g0, lr0, lf0, d0, ge), sig, mode="nearest")
    N1 = gaussian_filter(np.histogram(g, ge)[0].astype(float), sig[0], mode="nearest")
    N0 = gaussian_filter(np.histogram(g0, ge)[0].astype(float), sig[0], mode="nearest")
    peak = 1 / ((2 * np.pi) ** 1.5 * np.prod(sig[:3]))
    # floor: half a null at the kernel peak, scaled by the fraction of nulls at this G with dchi2/window >= t, so that
    # where no null lands nearby a gain beyond anything the nulls reach at this G still counts
    S0G = gaussian_filter(tail_hist(g0, lr0, lf0, d0, ge).sum(axis=(1, 2)), (sig[0], 0), mode="nearest")
    prior = PSEUDO * peak * (S0G + 0.5) / (N0[:, None] + 0.5)
    fdr = (N1 / N0)[:, None, None, None] * (S0 + prior[:, None, None, :]) / np.maximum(S1, peak)
    return np.minimum(np.minimum.accumulate(np.minimum(fdr, 1.0), axis=-1), 1.0)


def lookup(qmap, ge, g, lr, lf, d):
    gi = np.clip(np.digitize(g, ge) - 1, 0, len(ge) - 2)
    ri = np.clip(np.digitize(lr, LR_EDGES) - 1, 0, len(LR_EDGES) - 2)
    fi = np.clip(np.digitize(lf, LF_EDGES) - 1, 0, len(LF_EDGES) - 2)
    ti = np.searchsorted(T_GRID, d, side="right") - 1   # largest grid threshold <= d
    q = np.ones(len(g))
    ok = np.isfinite(d) & (ti >= 0)
    q[ok] = qmap[gi[ok], ri[ok], fi[ok], ti[ok]]
    return q


def in_library(g, lib):
    return (g < G_SPLIT) if lib == "bright" else (g >= G_SPLIT)


def make(cat, smooth=1.0, null=None, extra=None):
    """null: mask of the nulls in cat (default null_mask). extra: catalogue rows of further nulls that are not targets."""
    ok = ((cat["status"] == "ok") & cat["dchi2_win"].notna()).to_numpy(bool) & ~not_judged(cat)
    null = null_mask(cat) if null is None else null
    x = (*coords(cat["g"], cat["rho"], cat["f"]), cat["dchi2_win"].to_numpy(float))
    x0 = [v[ok & null] for v in x]
    if extra is not None:
        e = (*coords(extra["g"], extra["rho"], extra["f"]), extra["dchi2_win"].to_numpy(float))
        x0 = [np.r_[u, v] for u, v in zip(x0, e)]
    maps = {}
    for lib, ge in G_EDGES.items():
        m, m0 = ok & in_library(x[0], lib), in_library(x0[0], lib)
        maps[lib] = build_map(*(v[m] for v in x), [v[m0] for v in x0], ge, SIGMA[lib], smooth)
    return maps


def with_edges(maps):
    """maps from make() in the form that load() returns"""
    return {k: (v, G_EDGES[k]) for k, v in maps.items()}


def catalogue_maps(cat, low, nss, clean, smooth=1.0):
    """(map of the catalogue, map of the NSS nulls alone). low: rows of the low-RUWE nulls; nss, clean: masks of all NSS nulls in cat and of those without
    a confirmed companion."""
    alone, pooled = make(cat, smooth, nss), make(cat, smooth, clean, low)
    close = 0.5 * (LR_EDGES[1:] + LR_EDGES[:-1]) < np.log10(POOL_RHO)
    for lib in pooled:
        pooled[lib][:, close] = alone[lib][:, close]
    return pooled, alone


def read_companions(path):
    if path == "none":
        return np.array([], np.int64)
    from astropy.table import Table
    t = Table.read(path)
    return np.asarray(t["source_id"], np.int64)[np.asarray(t["confirmed"], bool)]


def save(maps, path, smooth, nss):
    np.savez_compressed(path, **{f"q_{k}": v.astype(np.float32) for k, v in maps.items()},
                        **{f"nss_{k}": v.astype(np.float32) for k, v in nss.items()},
                        **{f"g_{k}": v for k, v in G_EDGES.items()}, lr=LR_EDGES, lf=LF_EDGES, t=T_GRID,
                        smooth=smooth, **{f"sigma_{k}": np.array(v) for k, v in SIGMA.items()}, pseudo=PSEUDO)


def load(path, kind="q"):
    """kind 'nss': the map of the NSS nulls alone"""
    z = np.load(path)
    return {k: (z[f"{kind}_{k}"], z[f"g_{k}"]) for k in G_EDGES}


def qvalues(maps, g, rho, f, d):
    """q for arbitrary (G, rho, f, dchi2/window), e.g. injections; maps from load()."""
    g, lr, lf = coords(g, rho, f)
    d = np.asarray(d, float)
    q = np.ones(len(g))
    for lib, (qm, ge) in maps.items():
        m = in_library(g, lib)
        q[m] = lookup(qm, ge, g[m], lr[m], lf[m], d[m])
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cat"); ap.add_argument("control"); ap.add_argument("companions"); ap.add_argument("out")
    ap.add_argument("--smooth", type=float, default=1.0)
    a = ap.parse_args()
    cat = pd.read_parquet(a.cat)
    control = pd.read_parquet(a.control)
    low = control[low_ruwe_mask(control) & ~control["source_id"].isin(cat["source_id"])]
    nss = null_mask(cat)
    clean = nss & ~cat["source_id"].isin(read_companions(a.companions)).to_numpy()
    maps, alone = catalogue_maps(cat, low, nss, clean, a.smooth)
    save(maps, a.out, a.smooth, alone)
    q = qvalues(load(a.out), cat["g"], cat["rho"], cat["f"], cat["dchi2_win"])
    ok = (cat["status"] == "ok").to_numpy()
    print(f"{nss.sum()} NSS nulls, {clean.sum()} without companion, {len(low)} low-RUWE nulls; q < 0.01: {np.sum(ok & (q < 0.01))}, q < 0.05: {np.sum(ok & (q < 0.05))} of {ok.sum()} fitted")


if __name__ == "__main__":
    main()
