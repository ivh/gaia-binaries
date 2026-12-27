"""Does the companion of a 1-D fit stay in place in both halves of the mission? As null_companions.py, for scripts/fit_1d.py.

    uv run scripts/faint_split.py candidates|nulls|red [-j 3] [--gain 0.5]    # fits with gain > 0.5 per window at 40-250 mas -> data/faint/split_SET.ecsv

The transits up to the median one and after it are fitted separately. Confirmed: each half agrees with the full fit at the mean epoch of the half (within 20 mas, mirror allowed above f = 0.6; flux ratios within a
factor 2) and keeps half of its gain. Not conclusive below 40 mas: an LSF error looks like a close pair in both halves.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import fit_1d as F  # noqa: E402
import lsf_1d as M  # noqa: E402

NEAR, F_RATIO, EQUAL = 20.0, 2.0, 0.6
SETS = {"candidates": ("candidate_fits", "candidates"), "nulls": ("null_fits", "fields"), "red": ("red_fits", "red")}


def chosen(r):
    """Quadratic model if chi2 drops by more than 0.5 per window, as in the catalogue."""
    a, b = r["linear"], r["quad"]; return b if (a["chi2"] - b["chi2"]) / a["nwin"] > 0.5 else a


def at(m, t):
    k = lambda x: 0.0 if x is None or not np.isfinite(x) else x
    return np.array([m["dra"] + k(m.get("mu_ra")) * t + k(m.get("acc_ra")) * t * t / 2, m["ddec"] + k(m.get("mu_dec")) * t + k(m.get("acc_dec")) * t * t / 2])


def load(folder):
    """Fits of a folder made with the present fitter and LSF, the model as chosen()."""
    import pandas as pd
    sig, o = F.signature(), []
    for f in (M.OUT / folder).glob("*.json"):
        r = json.loads(f.read_text())
        if r.get("sig") != sig:
            raise SystemExit(f"{folder}: fits of another fitter or LSF, run faint_candidates.py first")
        if "linear" in r:
            m = chosen(r); o.append(dict(id=r["id"], g=r["g"], c=r["c"], model=m["model"]) | {k: v for k, v in m.items() if k != "model"})
    return pd.DataFrame(o)


def nulls():
    """All null fits; confirmed = a real pair by the split test, to be left out. The test covers every null with gain > 0.5 at 40-250 mas, whatever the threshold, so that no rule is favoured."""
    import pandas as pd
    red = Table.read(M.ROOT / "selections/faint_red.ecsv"); n = pd.concat([load("null_fits"), load("red_fits").query("id in @k", local_dict=dict(k=red["source_id"][red["role"] == "null"].tolist()))]); ok = []
    for x in ("nulls", "red"):
        t = Table.read(M.OUT / f"split_{x}.ecsv"); ok += t["source_id"][t["confirmed"]].tolist()
    n["confirmed"] = n.id.isin(ok); return n.reset_index(drop=True)


COLOUR = [1.7, 2.5]


def threshold(null, g, c, rho, f, far=0.03, least=100):
    """Gain exceeded by far/2 of the clean nulls of similar magnitude and the same colour class, in the regime f < 0.1 or f > 0.1 at 40-250 mas. The nearest `least` stars in G if fewer lie within 0.75 mag."""
    x = null[(np.digitize(null.c, COLOUR) == np.digitize(c, COLOUR)) & ~null.confirmed]; d = (x.g - g).abs(); x = x[d < 0.75] if (d < 0.75).sum() >= least else x.loc[d.sort_values().index[:least]]
    return np.quantile(np.where(((x.f < 0.1) == (f < 0.1)) & x.rho.between(40, 250), x.gain, 0), 1 - far / 2, method="higher")


def rows(folder, sid, where):
    import pyarrow.parquet as pq
    if folder != "fields":
        return pq.read_table(M.OUT / folder / f"{sid}.parquet").to_pylist()
    return pq.read_table(M.OUT / "fields" / f"{where}.parquet", filters=[("source_id", "=", sid)]).to_pylist()


def test(job):
    r, folder, where = job; os.nice(10); o = M.rows_to_windows(rows(folder, r["id"], where), {r["id"]: r["g"]}, {r["id"]: r["c"]}); full, lib, mid = chosen(r), M.LSF1D(), np.median(np.unique(o["tid"])); out = dict(source_id=r["id"], g=r["g"], bp_rp=r["c"], **{k: full[k] for k in ("gain", "rho", "f")}); good = True
    for n, m in (("1", o["tid"] <= mid), ("2", o["tid"] > mid)):
        s = F.Star({k: v[m] for k, v in o.items()}, lib)
        if s.nwin < 40:
            return out | dict(confirmed=False, note="too few windows")
        x = F.fit(s, ("linear", "quad")); h = chosen({k: F.row(s, k, v) for k, v in x.items()}); t = s.t.mean(); a, b = at(h, t), at(full, t); d = np.hypot(*(a - b))
        if h["f"] > EQUAL and full["f"] > EQUAL:
            d = min(d, np.hypot(*(a + b)))
        out |= {f"d{n}": d, f"f{n}": h["f"], f"gain{n}": h["gain"]}; good &= bool(d < NEAR and abs(np.log(h["f"] / full["f"])) < np.log(F_RATIO) and h["gain"] > full["gain"] / 2)
    return out | dict(confirmed=good, note="")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("set", choices=SETS); ap.add_argument("-j", type=int, default=3); ap.add_argument("--gain", type=float, default=0.5); a = ap.parse_args()
    fits, folder = SETS[a.set]; where = {int(i): f.stem for f in (M.OUT / "fields").glob("*.ecsv") for i in Table.read(f)["source_id"]} if folder == "fields" else {}; jobs = []
    for f in sorted((M.OUT / fits).glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("sig") != F.signature():
            raise SystemExit(f"{f}: fit of another fitter or LSF, run faint_candidates.py first")
        if "linear" in r and chosen(r)["gain"] > a.gain and 40 <= chosen(r)["rho"] <= 250:
            jobs.append((r, folder, where.get(r["id"])))
    with Pool(a.j) as p:
        t = p.map(test, jobs, chunksize=1)
    cols = list(dict.fromkeys(k for x in t for k in x)); t = Table({k: [x.get(k, np.nan) for x in t] for k in cols}); t.write(M.OUT / f"split_{a.set}.ecsv", overwrite=True)
    for lo, hi in ((40, 60), (60, 250)):
        for faint in (False, True):
            m = (t["rho"] >= lo) & (t["rho"] < hi) & ((t["f"] < 0.1) == faint); print(f"{a.set} {lo}-{hi} mas, f {'<' if faint else '>'} 0.1: {m.sum()}, confirmed {t['confirmed'][m].sum()}")


if __name__ == "__main__":
    main()
