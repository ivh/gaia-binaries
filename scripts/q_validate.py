"""Out-of-fold test of the q-value detection rule (numbers of Table thr and of the false-alarm paragraph).

    uv run scripts/q_validate.py [CATALOGUE.parquet] [OUT.json]

The in-sample nulls are split into five folds; each fold is scored with a q map built from the other four, so no null
judges itself. Per library and q cut: detections and FDR = (nulls passing / nulls) x targets / detections. Also the
false detections predicted when the out-of-fold null detection rate is weighted with the A_h distribution of the targets
(bins of A_h / selection cut), and the same for the superseded G-bin thresholds, re-derived per fold.
For the main range, and separately for the near-floor detections, also report a plug-in upper envelope
using the count outside the accepted sample at all separations. The counting intervals condition on the fitted maps and target counts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import det_threshold as DT  # noqa: E402
import qvalue as Q  # noqa: E402
from ingest import NEAR_FLOOR_RHO, PAIR_MAX, Q_DET  # noqa: E402

K, SEED = 5, 1
CUTS = [0.01, 0.02, 0.03, 0.04, 0.05]
HB = [1, 1.2, 1.5, 2, 3, 5, 1e9]


def gbin_thresholds(g, f, d, mask):
    thr = np.full(len(g), np.nan)
    for faint in (False, True):
        m = mask & ((f < DT.F_FAINT) == faint)
        for lo, hi in DT.merged_bins(g[m], DT.EDGES):
            s = m & (g >= lo) & (g < hi)
            thr[((f < DT.F_FAINT) == faint) & (g >= lo) & (g < hi)] = max(np.quantile(d[s], 1 - DT.FAR), DT.THR_FLOOR[
                "faint_companion" if faint else "bright_companion"])
    return thr


def main_contamination(ok, null, accepted, held, rho, hr, g, main=None):
    """Null odds of a detection in the range `main` (default: main sample) versus failing selection at all separations."""
    if main is None:
        main = (rho >= NEAR_FLOOR_RHO) & (rho <= PAIR_MAX)
    rng = np.random.default_rng(SEED)
    draws = np.zeros(50000)
    rows = []
    for lib, group in (("bright", g < Q.G_SPLIT), ("faint", g >= Q.G_SPLIT)):
        for lo, hi in zip(HB[:-1], HB[1:]):
            m = ok & group & (hr >= lo) & (hr < hi)
            sample = m & null
            n = int(sample.sum())
            k = int((sample & held & main).sum())
            fail = int((sample & ~held).sum())
            if not fail:
                raise ValueError(f"No null failures in {lib} [{lo}, {hi})")
            t, d = int(m.sum()), int((m & accepted).sum())
            # Condition on these two outcomes, excluding accepted nulls outside the main range.
            p = rng.beta(k + 0.5, fail + 0.5, len(draws))
            draws += (t - d) * p / (1 - p)
            rows.append(dict(library=lib, lo=lo, hi=hi, targets=t, accepted=d, nulls=n,
                             main=k, fail=fail, all_null=t * k / n, envelope=(t - d) * k / fail))
    if sum(r["targets"] for r in rows) != ok.sum():
        raise ValueError("IPD bins do not cover all eligible targets")
    return dict(bins=rows, detections=int((ok & accepted & main).sum()),
                above200=int((ok & null & held & main & (rho > 200)).sum()),
                all_null=sum(r["all_null"] for r in rows), envelope=sum(r["envelope"] for r in rows),
                envelope_p16_50_84=np.percentile(draws, [16, 50, 84]).tolist())


def main():
    cat_path = sys.argv[1] if len(sys.argv) > 1 else "data/catalogue/fullrun.parquet"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/catalogue/q_validate.json"
    c = pd.read_parquet(cat_path)
    ok = ((c["status"] == "ok") & c["dchi2_win"].notna()).to_numpy() & ~Q.bad_windows(c)
    clean = (c["flag"].fillna("") == "").to_numpy()
    null = Q.null_mask(c)
    g, f, d = (c[k].to_numpy(float) for k in ("g", "f", "dchi2_win"))
    hr, rho = c["hamp_rel"].to_numpy(float), c["rho"].to_numpy(float)
    fold = np.random.default_rng(SEED).integers(0, K, len(c))
    q_full = Q.qvalues({l: (v, Q.G_EDGES[l]) for l, v in Q.make(c, 1.0).items()}, c["g"], c["rho"], c["f"], c["dchi2_win"])
    q_cv = np.ones(len(c))
    thr_cv = gbin_thresholds(g, f, d, null)
    thr_full = thr_cv.copy()
    for k in range(K):
        A, B = null & (fold != k), null & (fold == k)
        q = Q.qvalues({l: (v, Q.G_EDGES[l]) for l, v in Q.make(c, 1.0, A).items()}, c["g"], c["rho"], c["f"], c["dchi2_win"])
        q_cv[B] = q[B]
        thr_cv[B] = gbin_thresholds(g, f, d, A)[B]
    libs = {"bright": g < 11, "faint": g >= 11, "all": np.ones(len(c), bool)}
    res = {"q_det": Q_DET, "cuts": {}, "ah_weighted": {}}
    for lib, ml in libs.items():
        N1, N0 = (ok & ml).sum(), (null & ml).sum()
        for cut in CUTS:
            det = ok & ml & (q_full < cut)
            nb = np.sum(null & ml & (q_cv < cut))
            res["cuts"].setdefault(lib, []).append(dict(cut=cut, det=int(det.sum()), nulls_passing=int(nb),
                                                        fdr=float(nb / N0 * N1 / det.sum())))
        for rule, det_all, det_oof in (("q", ok & clean & (q_full < Q_DET), np.where(null, ok & clean & (q_cv < Q_DET), False)),
                                       ("gbin", ok & clean & (d > thr_full), np.where(null, ok & clean & (d > thr_cv), False))):
            nd = (det_all & ml).sum()
            nf = nf60 = 0.0
            for lo, hi in zip(HB[:-1], HB[1:]):
                mt = ok & ml & (hr >= lo) & (hr < hi)
                mn = mt & null
                nf += det_oof[mn].mean() * mt.sum()
                nf60 += (det_oof & (rho < 60))[mn].mean() * mt.sum()
            res["ah_weighted"].setdefault(lib, {})[rule] = dict(
                det=int(nd), null_rate=float(det_oof[null & ml].mean()), fdr_unweighted=float(det_oof[null & ml].mean() * N1 / nd),
                false=float(nf), fdr=float(nf / nd), below60=float(nf60 / nf))
    res["main_range"] = main_contamination(ok, null, ok & clean & (q_full < Q_DET),
                                            null & clean & (q_cv < Q_DET), rho, hr, g)
    res["near_floor"] = main_contamination(ok, null, ok & clean & (q_full < Q_DET),
                                            null & clean & (q_cv < Q_DET), rho, hr, g, main=rho < NEAR_FLOOR_RHO)
    Path(out).write_text(json.dumps(res, indent=1))
    main_range = res["main_range"]
    print(f"Main range: {main_range['detections']} detections, all-null prediction "
          f"{main_range['all_null']:.1f}, upper envelope {main_range['envelope']:.1f} "
          f"(counting p16/50/84: {np.round(main_range['envelope_p16_50_84'], 1)})")
    for lib in libs:
        print(lib, " ".join(f"q<{r['cut']}: {r['det']} ({100 * r['fdr']:.2f} %, {r['nulls_passing']} nulls)" for r in res["cuts"][lib]))
        for rule, r in res["ah_weighted"][lib].items():
            print(f"   {rule}: det {r['det']}, null rate {100 * r['null_rate']:.2f} %, FDR {100 * r['fdr_unweighted']:.2f} %, "
                  f"A_h-weighted {r['false']:.0f} = {100 * r['fdr']:.2f} % (below 60 mas {r['below60']:.2f})")


if __name__ == "__main__":
    main()
