"""Profile companion flux on the original sky track independently of the AC8 joint refit."""
import json
import os
import time

import numpy as np
import pandas as pd

from ac8_refit import BASE, L, model


def profile(s, windows, width):
    env, q = model(s, windows, width)
    proj = env["sepv"](q)
    n = len(windows)
    env["window_chi2"](np.zeros(n), 0.)
    start = env["LAST"]["x0"].copy()
    # Use the same two choices of centroid initialization at all fluxes, including zero.
    values = {}
    def evaluate(f):
        f = float(f)
        if f not in values:
            # Far outside the window the cold search can put the primary fully off chip
            # at f=0. Retain the finite centroid solution, as for joint_fit's single star.
            with np.errstate(invalid="ignore", divide="ignore"):
                c = env["profiled_chi2"](proj, f, start)
                if not np.isfinite(c).all():
                    cold = env["window_chi2"](proj, f)
                    warm = env["window_model"](proj, f, x0_init=start)
                    c = np.fmin(cold, (warm**2 * env["W2"]).sum(axis=1))
            if not np.isfinite(c).all():
                raise ValueError(f"{s.source_id} no finite profile at {f}")
            values[f] = float(c.sum() / n)
        return values[f]

    for f in np.minimum(1., q[4]*np.arange(0., 2.01, .25)):
        evaluate(f)
    while max(values) < 1 and min(values, key=values.get) == max(values):
        evaluate(min(1., 1.5*max(values)))
    # Refine the best grid interval twice, without assuming convexity across the grid.
    for _ in range(2):
        grid = sorted(values)
        i = grid.index(min(grid, key=values.get))
        for j in (i - 1, i + 1):
            if 0 <= j < len(grid):
                evaluate(.5*(grid[i] + grid[j]))
    f = min(values, key=values.get)
    result = dict(flux=f, gain=values[0.] - values[f], original_gain=values[0.] - values[float(q[4])],
                  grid=sorted(values.items()))
    env.clear()
    return {f"{k}_{width}": v for k, v in result.items()}


def main():
    os.environ["GAIA_OFFLINE"] = "1"
    if L.TIME_PER_CCD or os.environ.get("GAIA_RELEASE_LSF"):
        raise ValueError("use default empirical LSF settings")
    cat = pd.read_csv(BASE / "selection.csv", dtype={"tile": str, "matched_to": str})
    out = BASE / "profiles"
    out.mkdir(exist_ok=True)
    for i, s in enumerate(cat.itertuples(), 1):
        dest = out / f"{s.source_id}.json"
        if dest.exists():
            continue
        start = time.monotonic()
        wins = L.read_windows(BASE / "images" / f"{s.source_id}.parquet", ac_trim=2)
        assert len(wins) == json.loads((BASE / "pairs" / dest.name).read_text())["used"]
        row = dict(source_id=int(s.source_id))
        for width in (12, 8):
            row.update(profile(s, wins, width))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(dest)
        print(i, s.source_id, round(time.monotonic()-start, 2), round(row['flux_12'], 4),
              round(row['flux_8'], 4), flush=True)


if __name__ == "__main__":
    main()
