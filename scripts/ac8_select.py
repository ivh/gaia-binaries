"""Freeze the AC aperture experiment before measuring any cropped profiles."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

OUT = Path("data/ac8")
RNG = np.random.default_rng(20261216)


def draw(d, n):
    return d.sort_values("source_id").sample(n=n, random_state=RNG).copy()


def load(control):
    source = "fullrun_control" if control else "fullrun"
    edges = "ac_edges_control" if control else "ac_edges"
    cat = pd.read_parquet("data/catalogue/control.parquet" if control else "data/catalogue/fullrun.parquet")
    d = pd.read_csv(f"data/catalogue/{edges}/sources.csv", dtype={"tile": str})
    d = d.merge(cat[["source_id", "wide", "ecl_lat", "dchi2_win", "chi2_single", "q"]],
                on="source_id", validate="1:1")
    d["origin"] = source
    phi = np.deg2rad(d.neighbour_pa)
    d["dr4_distance"] = np.minimum.reduce([np.hypot(d.dra - k*d.separation*np.sin(phi),
                                                    d.ddec - k*d.separation*np.cos(phi)) for k in (1, -1)])
    return d


def matched(ref, pool):
    def features(d):
        return np.c_[d.g / .6, d.rho / np.where(d.rho > 400, 40., 15.), np.log(d.f) / .4,
                     np.log(d.n_win) / .5, (d.g < 11) * 2., (d.model == "quad") * 1.5]
    i, j = linear_sum_assignment(cdist(features(ref), features(pool)))
    out = pool.iloc[j].copy()
    out["matched_to"] = ref.iloc[i].source_id.astype(str).to_numpy()
    return out


def select():
    d, c = load(False), load(True)
    w = d[d.rho > 400]
    c = c[~c.source_id.isin(w.source_id) & (c.rho > 400)]
    known = c[c.dr4_distance < 20]
    faint = known[known.f < .15]
    confirmed = pd.concat([faint, draw(known[known.f >= .15], 48-len(faint))])
    wide_ref = draw(w[(w.role == "secondary") & (w.f < .15)], 48)
    wide_ctl = matched(wide_ref, c[c.role == "unmatched"])
    near = d[d.rho.between(40, 200)]
    other = near[near.role == "secondary"]
    close = pd.concat([draw(other[other.delta_g < -3], 32), draw(other[other.delta_g.between(-3, -1)], 16),
                       draw(other[other.delta_g > -1], 16)])
    comparison = matched(close, near[near.role == "unmatched"])
    parts = dict(wide_target=w, wide_resolved=confirmed, wide_comparison=wide_ctl,
                 close_secondary=close, close_comparison=comparison)
    sample = pd.concat([x.assign(group=name) for name, x in parts.items()], ignore_index=True)
    assert sample.source_id.is_unique
    return sample.sample(frac=1, random_state=RNG)


def fetch_plan(sample):
    images = OUT / "images"
    images.mkdir(parents=True, exist_ok=True)
    plan = []
    for row in sample.itertuples():
        name = f"{row.source_id}.parquet"
        dest = images / name
        if dest.exists():
            continue
        tile = str(row.tile)
        assert tile.isalnum() and row.origin in ("fullrun", "fullrun_control")
        for root in ("fullrun_boom", row.origin):
            local = Path("data") / root / "images" / tile / name
            if local.is_file():
                dest.symlink_to(local.resolve())
                break
        else:
            plan.append(f"get /home/tom/gaia/data/{row.origin}/images/{tile}/{name} {dest}")
    (OUT / "fetch.sftp").write_text("\n".join(plan) + "\n")
    print(len(plan), "images to fetch")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "selection.csv"
    if path.exists():
        sample = pd.read_csv(path, dtype={"tile": str, "matched_to": str})
    else:
        sample = select()
        sample.to_csv(path, index=False, mode="x")
    print(sample.groupby("group")[["g", "rho", "f", "n_win"]].median().round(3))
    print(pd.crosstab(sample.group, sample.g < 11))
    fetch_plan(sample)
