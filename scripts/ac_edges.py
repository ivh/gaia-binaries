"""Measure light near the AC edges of the windows used in published detections. No refitting.

    uv run scripts/ac_edges.py data/fullrun/images data/catalogue/ac_edges
    uv run scripts/ac_edges.py data/fullrun_control/images data/catalogue/ac_edges_control --control

Select detections above 250 mas, 40-250 mas detections in DR4 resolved pairs and a
random comparison sample without such a match. --available-only restricts to a local
subset, which need not be representative. The comparison sample is drawn before
checking image availability. Outputs sources.csv and transits.csv in a new directory.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lsf import REV_MIN, transit_rev, transit_year


def measure(rows):
    """Match lsf.read_windows cuts, retaining the outer two columns on each side."""
    records = []
    for r in rows:
        tid = r["transit_id"]
        if r["g_class"] > 1 or transit_rev(tid) < REV_MIN:
            continue
        blocks = [np.asarray(w, float) for w in r["af19_samples"] if w is not None]
        if not blocks:
            continue
        flat = np.concatenate(blocks)
        k = 0
        for i in range(1, 10):
            al, ac = r["n_samp_al"][i], r["n_samp_ac"][i]
            if not al * ac:
                continue
            w = flat[k:k + al * ac].reshape(al, ac)
            k += al * ac
            if i == 1 or r["gates"][i] >= 64 or not np.isfinite(r["sample_pos_al"][i]):
                continue
            p = np.nansum(w, axis=1)
            if not 2 <= p.argmax() <= al - 3 or p.max() <= 0:
                continue
            if (al, ac) != (18, 12):
                raise ValueError(f"unexpected window {w.shape} in transit {tid}")
            flux = p.sum()
            lo, hi = np.nansum(w[:, :2]), np.nansum(w[:, -2:])
            good = flux > 0 and np.isfinite(w).all()
            records.append((tid, r["scan_pos_angle"][i] % 360, (lo + hi) / flux if good else np.nan,
                            (lo - hi) / flux if good else np.nan))
    return pd.DataFrame(records, columns=["transit_id", "theta", "edge", "asym"])


def select(control, count, seed):
    cat = pd.read_parquet("data/catalogue/control.parquet" if control else "data/catalogue/fullrun.parquet")
    pairs = pd.read_parquet("data/xmatch_control/resolved_pair.parquet" if control else "data/xmatch/resolved_pair.parquet")
    pairs = pairs.loc[pairs.groupby("target").separation.idxmin()].copy()
    # Do this before the left join, which can cast a 64-bit identifier to float.
    secondary = pairs.target == pairs.source_id_secondary
    pairs["role"] = np.where(secondary, "secondary", "primary")
    pairs["neighbour_pa"] = (pairs.position_angle + 180 * secondary) % 360
    pairs["delta_g"] = np.where(secondary, -1, 1) * (pairs.g_secondary - pairs.g_primary)
    cat = cat[cat.detected & (cat.rho >= 40)].copy()
    cat["reduced_chi2"] = cat.chi2_lin.where(cat.model == "lin", cat.chi2_quad) / cat.dof
    cat = cat.join(pairs.set_index("target")[["role", "neighbour_pa", "separation", "delta_g"]], on="source_id")
    cat["role"] = cat.role.fillna("unmatched")
    take = (cat.role != "unmatched") | (cat.rho > 250)
    pool = cat[~take].sort_values("source_id")
    take.loc[pool.sample(n=min(count, len(pool)), random_state=seed).index] = True
    return cat.loc[take, ["source_id", "tile", "g", "rho", "pa", "f", "role", "neighbour_pa", "separation",
                          "delta_g", "reduced_chi2", "n_win", "n_tr", "model", "tref", "dra", "ddec",
                          "mu_ra", "mu_dec", "acc_ra", "acc_dec"]]


def fitted_ac(s, tr):
    dt = np.array([transit_year(int(tid)) for tid in tr.index]) - s.tref
    x, y = s.dra + s.mu_ra * dt, s.ddec + s.mu_dec * dt
    if s.model == "quad":
        x += 0.5 * s.acc_ra * dt**2
        y += 0.5 * s.acc_dec * dt**2
    theta = np.deg2rad(tr.theta)
    return x * np.cos(theta) - y * np.sin(theta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--available-only", action="store_true")
    parser.add_argument("--comparison", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    selected = select(args.control, args.comparison, args.seed)
    jobs = [(s, args.images / s.tile / f"{s.source_id}.parquet") for s in selected.itertuples(index=False)]
    available = [(s, path) for s, path in jobs if path.is_file()]
    print(f"{len(available)} of {len(jobs)} selected sources have images", flush=True)
    if not available or (not args.available_only and len(available) < len(jobs)):
        raise SystemExit("missing images")
    args.out.mkdir(parents=True)
    summaries = []
    with (args.out / "transits.csv").open("w") as out:
        for i, (s, path) in enumerate(available):
            wins = measure(pq.read_table(path).to_pylist())
            start = wins.groupby("transit_id").theta.transform("first")
            wins["theta"] = start + (wins.theta - start + 180) % 360 - 180
            tr = wins.groupby("transit_id").median()
            if len(wins) != s.n_win or len(tr) != s.n_tr:
                raise ValueError(f"{s.source_id}: window or transit count differs from the catalogue")
            tr["source_id"] = s.source_id
            # Fixed DR4 neighbour position. The fitted pair follows its catalogue track.
            tr["projected_ac"] = s.separation * np.sin(np.deg2rad(s.neighbour_pa - tr.theta))
            tr["fitted_ac"] = fitted_ac(s, tr)
            signed = tr.asym * np.sign(tr.projected_ac)
            opposite = (tr.fitted_ac * tr.projected_ac < 0) & signed.notna()
            tr.to_csv(out, header=i == 0)
            summaries.append(dict(s._asdict(), edge=tr.edge.median(), signed_asym=signed.median(),
                                  usable=tr.edge.count(), towards=(signed > 0).sum() if signed.count() else None,
                                  opposite=opposite.sum(), towards_when_opposite=(signed[opposite] > 0).sum()))
            if (i + 1) % 500 == 0:
                print(i + 1, flush=True)
    pd.DataFrame(summaries).to_csv(args.out / "sources.csv", index=False)


if __name__ == "__main__":
    main()
