"""Summarise the paired aperture test. Ratios compare a refitted source with itself."""
import json

import numpy as np
import pandas as pd

from ac8_library import BASE


def distance(x, y, u, v):
    return np.minimum(np.hypot(x-u, y-v), np.hypot(x+u, y+v))


def read(use_retries=True):
    cat = pd.read_csv(BASE / "selection.csv", dtype={"tile": str, "matched_to": str})
    pairs = pd.DataFrame([json.loads(f.read_text()) for f in (BASE / "pairs").glob("*.json")])
    d = cat.merge(pairs, on="source_id", validate="1:1")
    d = d.merge(pd.read_csv(BASE / "coverage.csv"), on=["source_id", "group"], validate="1:1")
    if len(d) != len(pairs) or not d.used.eq(d.common).all():
        raise ValueError("coverage or source mismatch")
    d["retried"] = False
    for w in (12, 8):
        d[f"fit_source_{w}"] = "pairs"
    if use_retries:
        for path in (f for sub in ("retry", "single", "direct") for f in (BASE / sub).glob("*.json")):
            alt = json.loads(path.read_text())
            i, = d.index[d.source_id == alt["source_id"]]
            assert alt["used"] == d.at[i, "used"]
            d.at[i, "retried"] = True
            for w in (12, 8):
                status, chi = f"status_{w}", f"chi2_{w}"
                if alt[status] > 0 and (d.at[i, status] <= 0 or alt[chi] < d.at[i, chi]):
                    for k, v in alt.items():
                        if k.endswith(f"_{w}"):
                            d.at[i, k] = v
                    d.at[i, f"fit_source_{w}"] = path.parent.name
    d["converged"] = (d.status_12 > 0) & (d.status_8 > 0)
    ok = d.converged & (d.dchi2_win_12 > 0) & (d.dchi2_win_8 > 0)
    d["valid_pair"] = ok
    d["gain_ratio"] = (d.dchi2_win_8 / d.dchi2_win_12).where(ok)
    d["f_ratio"] = (d.f_8 / d.f_12).where(ok)
    d["shift"] = distance(d.dra_8, d.ddec_8, d.dra_12, d.ddec_12).where(ok)
    d["baseline_shift"] = distance(d.dra, d.ddec, d.dra_12, d.ddec_12)
    d["baseline_gain_ratio"] = d.dchi2_win_12 / d.dchi2_win
    d["same_position"] = d["shift"] <= np.maximum(10., .1*d.rho_12)
    profiles = [json.loads(f.read_text()) for f in (BASE / "profiles").glob("*.json")]
    if profiles:
        p = pd.DataFrame(profiles).drop(columns=["grid_8", "grid_12"])
        d = d.merge(p, on="source_id", how="left", validate="1:1")
        d["track_flux_ratio"] = d.flux_8 / d.flux_12.where(d.flux_12 > 0)
    d["group_label"] = d.group
    w = d.group == "wide_target"
    d.loc[w, "group_label"] = "wide_" + d.loc[w, "role"]
    narrow = d.group == "close_secondary"
    d.loc[narrow & (d.delta_g < -3), "group_label"] = "close_bright_neighbour"
    d.loc[narrow & (d.delta_g >= -3), "group_label"] = "close_other_neighbour"
    return d


def summary(d):
    grouped = d.groupby("group_label")
    out = grouped.agg(
        n=("source_id", "size"), median_gain_ratio=("gain_ratio", "median"),
        median_flux_ratio_change=("f_ratio", "median"), median_shift_mas=("shift", "median"),
        same_position=("same_position", "sum"), gain_below_quarter=("gain_ratio", lambda x: (x < .25).sum()),
        flux_below_half=("f_ratio", lambda x: (x < .5).sum()),
        original_no_gain=("fixed_dchi2_win_8", lambda x: (x <= 0).sum()),
        converged=("converged", "sum"), valid=("valid_pair", "sum"))
    if "track_flux_ratio" in d:
        out["track_flux_ratio"] = grouped.track_flux_ratio.median()
        out["track_denominator_nonzero"] = grouped.track_flux_ratio.count()
        out["track_below_half"] = grouped.track_flux_ratio.apply(lambda x: (x < .5).sum())
        out["track_zero"] = grouped.flux_8.apply(lambda x: (x == 0).sum())
        out["n_profiles"] = grouped.flux_8.count()
    return out


def contrasts(d):
    rng = np.random.default_rng(20261216)
    match = d[d.matched_to.notna()].merge(d, left_on="matched_to", right_on=d.source_id.astype(str),
                                         suffixes=("_control", ""), validate="1:1")
    rows = []
    for group, sub in match.groupby("group_label"):
        for key in ["f_ratio", "gain_ratio", "shift", "track_flux_ratio"]:
            if key not in sub:
                continue
            delta = (sub[key] - sub[key + "_control"]).dropna().to_numpy()
            if not len(delta):
                continue
            index = rng.integers(len(delta), size=(10000, len(delta)))
            low, high = np.quantile(np.median(delta[index], axis=1), [.025, .975])
            rows.append(dict(group=group, statistic=key, n=len(delta), median_difference=np.median(delta),
                             lower=low, upper=high))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = read()
    print(len(d), "completed", d.used.sum(), "windows")
    print("Solver status", d.groupby(["status_12", "status_8"]).size().to_dict())
    print(summary(d).round(3).to_string())
    print(contrasts(d).round(3).to_string(index=False))
    if len(d) == len(pd.read_csv(BASE / "selection.csv")) and "flux_8" in d and d.flux_8.notna().all():
        d.to_csv(BASE / "results.csv", index=False)
        read(False).to_csv(BASE / "first_pass.csv", index=False)
        summary(d).to_csv(BASE / "summary.csv")
        contrasts(d).to_csv(BASE / "contrasts.csv", index=False)
