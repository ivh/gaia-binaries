"""Compare q maps built from the two kinds of nulls: NSS orbits among the targets and low-RUWE stars of the control sample.

    uv run scripts/null_compare.py [TARGETS.parquet CONTROL.parquet]

Maps: nss (the present rule), low (low-RUWE stars only), high (only those with A_h above the selection cut, as all targets have), both (pooled),
max (per star the larger q of nss and low). Five folds over the nulls of both kinds: no null is judged by a map it helped to build. Prints, per library, the
accepted targets by class and the share of each kind of null that passes, then what changes among the detections.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import qvalue as Q  # noqa: E402
from ingest import NEAR_FLOOR_RHO, PAIR_MAX, Q_DET  # noqa: E402

K, SEED = 5, 1
KINDS = ("nss", "low", "high", "both", "max")


def all_maps(cat, nss, low):
    none = np.zeros(len(cat), bool)
    maps = {"nss": Q.make(cat, null=nss), "low": Q.make(cat, null=none, extra=low),
            "high": Q.make(cat, null=none, extra=low[low["hamp_rel"] >= 1]), "both": Q.make(cat, null=nss, extra=low)}
    return {k: {lib: (v, Q.G_EDGES[lib]) for lib, v in m.items()} for k, m in maps.items()}


def judge(maps, t):
    q = pd.DataFrame({k: Q.qvalues(m, t["g"], t["rho"], t["f"], t["dchi2_win"]) for k, m in maps.items()}, index=t.index)
    return q.assign(max=q[["nss", "low"]].max(axis=1))


def region(t):
    return np.select([t["rho"] < NEAR_FLOOR_RHO, t["rho"] <= PAIR_MAX], ["near_floor", "pair"], "outside")


def load(cat_path, ctl_path):
    cat, ctl = pd.read_parquet(cat_path), pd.read_parquet(ctl_path)
    return cat, ctl[Q.low_ruwe_mask(ctl) & ~ctl["source_id"].isin(cat["source_id"])].reset_index(drop=True)


def crossval(cat, nss, low):
    """out-of-fold q of every null, by the maps of KINDS"""
    rng = np.random.default_rng(SEED)
    fc, fl = rng.integers(0, K, len(cat)), rng.integers(0, K, len(low))
    qn, ql = [], []
    for k in range(K):
        maps = all_maps(cat, nss & (fc != k), low[fl != k])
        qn.append(judge(maps, cat[nss & (fc == k)])); ql.append(judge(maps, low[fl == k]))
    return pd.concat(qn).sort_index(), pd.concat(ql).sort_index()


def main():
    cat, low = load(*(sys.argv[1:3] or ("data/catalogue/fullrun.parquet", "data/catalogue/control.parquet")))
    nss = Q.null_mask(cat)
    ok = ((cat["status"] == "ok") & (cat["flag"].fillna("") == "") & cat["dchi2_win"].notna()).to_numpy(bool)
    q = judge(all_maps(cat, nss, low), cat)
    qn, ql = crossval(cat, nss, low)
    n = cat[nss]
    print(f"{len(n)} NSS nulls, {len(low)} low-RUWE nulls, {(low['hamp_rel'] >= 1).sum()} of them above the A_h cut")
    rows = []
    for lib in Q.G_EDGES:
        mt, mn, ml = (Q.in_library(t["g"], lib).to_numpy() for t in (cat, n, low))
        mh = ml & (low["hamp_rel"] >= 1).to_numpy()
        for k in KINDS:
            acc = {r: int(np.sum(ok & mt & (q[k] < Q_DET) & (region(cat) == r))) for r in ("pair", "near_floor")}
            r = dict(library=lib, map=k, **acc)
            for name, t, qq, m in (("nss", n, qn, mn), ("low", low, ql, ml), ("low_high_Ah", low, ql, mh)):
                for reg in ("pair", "near_floor"):
                    r[f"{name}:{reg}"] = f"{np.sum((qq[k] < Q_DET).to_numpy() & (region(t) == reg) & m)}/{m.sum()}"
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    now = ok & (q["nss"] < Q_DET)
    for k in KINDS[1:]:
        new = ok & (q[k] < Q_DET)
        for name, m in ((f"gained with {k}", new & ~now), (f"lost with {k}", now & ~new)):
            for lib in Q.G_EDGES:
                t = cat[m & Q.in_library(cat["g"], lib) & (region(cat) == "pair")]
                print(f"{name:17s} {lib:6s} pairs {len(t):6d}" + (f"  median G {t.g.median():.2f} rho {t.rho.median():.0f} f {t.f.median():.3f} "
                      f"dchi2/win {t.dchi2_win.median():.2f}  f<0.1: {(t.f < 0.1).mean():.0%}  G<5.6: {(t.g < 5.6).sum()}" if len(t) else ""))


if __name__ == "__main__":
    main()
