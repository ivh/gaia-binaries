"""Paired local refits from the catalogue solution, with and without the AC edges.

After ac8_select.py, SFTP download, and ac8_library.py for each magnitude range:
    nice -n 10 uv run scripts/ac8_refit.py
Uses the catalogue's chosen model and epoch in both apertures. This is a stability
test of that solution, not a new blind search. No q map is applied to the AC8 fit.
"""
import argparse
import json
import os
import pickle
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import lsf as L
from ac8_library import BASE, TEMPLATES

# Reuse the exact window profiling, analytic Jacobian and minimizer from joint_fit.
PATH = Path(__file__).with_name("joint_fit.py")
SOURCE = PATH.read_text()
BODY = SOURCE[SOURCE.index("GS = 0.5"):SOURCE.index("def fit_powell(")]
MODEL = compile(BODY, str(PATH), "exec")
# For retries allow starts below 0.02 and more LM iterations, without changing joint_fit.
RETRY_BODY = BODY.replace("max(q0[4], 0.02)", "max(q0[4], 1e-5)").replace("max_nfev=200", "max_nfev=800")
RETRY = compile(RETRY_BODY, str(PATH), "exec")
# Some faint companions put the profiled primary on the wrong peak. Also try the
# single-star centroids at the first iteration, then use the usual LM updates.
FROM_SINGLE = compile(RETRY_BODY.replace("    npq = len(q0)",
    "    WARM.update(x0=single_x0, wsep=sepv(q0), f=q0[4])\n    npq = len(q0)"), str(PATH), "exec")


@lru_cache
def library(name, width):
    path = BASE / f"{name}.pkl" if width == 8 else Path("data/epoch_image") / (TEMPLATES[name] + "_lsf.pkl")
    data = pickle.loads(path.read_bytes())
    if width == 8 and data["ac_trim"] != 2:
        raise ValueError(f"wrong aperture in {path}")
    return data["lsfs"], data["noise"]


def model(s, windows, width, retry=False):
    name = "faint" if s.g >= 11 else "bright"
    lsfs, (L.A_REL, L.B_WIN) = library(name, width)
    wins = [dict(w, p=w["p"] if width == 8 else w["full"]) for w in windows]
    for w in wins:
        w["pk"] = L.peak(w["x"], w["p"])
    a = SimpleNamespace(visitcorr=None, quad=s.model == "quad")
    q0 = np.array([s.dra, s.ddec, s.mu_ra, s.mu_dec, s.f] + ([s.acc_ra, s.acc_dec] if a.quad else []))
    env = dict(np=np, L=L, wins=wins, a=a, TREF=s.tref, lsfs=lsfs, least_squares=least_squares)
    exec(RETRY if retry else MODEL, env)
    return env, q0


def refit(s, windows, width, retry=None, from_single=False, return_centres=False):
    env, q0 = model(s, windows, width, retry is not None)
    if from_single:
        env["window_chi2"](np.zeros(len(windows)), 0.)
        env["single_x0"] = env["LAST"]["x0"].copy()
        exec(FROM_SINGLE, env)
    fit = env["fit_lm"]
    n = len(windows)
    best = fit(q0)
    if retry is not None:
        prev, forced = retry
        cols = ["dra", "ddec", "mu_ra", "mu_dec", "f"] + (["acc_ra", "acc_dec"] if s.model == "quad" else [])
        starts = [np.array([prev[f"{k}_{width}"] for k in cols])]
        for f in (forced[f"flux_{width}"], s.f / 2, s.f / 8):
            trial = q0.copy()
            trial[4] = f
            starts.append(trial)
        candidates = [best] + [fit(start) for start in starts]
        best = min(candidates, key=lambda x: (not x.success, x.fun))
    for _ in range(2):
        q = best.x
        alt = fit(np.r_[-q[:4], min(q[4], .95), -q[5:]], fle1=True)
        if alt.fun >= best.fun - 1e-6 or (retry is not None and not alt.success):
            break
        best = alt
    q = best.x
    if return_centres:
        env.clear()
        return best.x0
    prof = env["profiled_chi2"]
    single = np.fmin(prof(np.zeros(n), 0., None), prof(np.zeros(n), 0., best.x0))
    fixed = prof(env["sepv"](q0), q0[4], None)
    matched = prof(env["sepv"](q), q[4], best.x0)
    chi = best.fun
    result = dict(chi2=chi, single=single.sum(), dchi2_win=(single.sum() - chi) / n,
                  fixed_dchi2_win=(single - fixed).mean(), frac=1 - chi / single.sum(),
                  redchi=chi / (16*n-len(q)), rho=np.hypot(*q[:2]),
                  pa=np.degrees(np.arctan2(*q[:2])) % 360, f=q[4], dra=q[0], ddec=q[1],
                  mu_ra=q[2], mu_dec=q[3], nfev=int(best.nfev), status=int(best.status))
    if s.model == "quad":
        result.update(acc_ra=q[5], acc_dec=q[6])
    env.clear()
    return {f"{k}_{width}": v for k, v in result.items()}, single - matched


def one(s, retry=None, from_single=False):
    start = time.monotonic()
    windows = L.read_windows(BASE / "images" / f"{s.source_id}.parquet", ac_trim=2)
    if not windows or any(w["src"] != s.source_id for w in windows):
        raise ValueError(f"missing or incorrect source {s.source_id}")
    tid = [w["tid"] for w in windows]
    result = dict(source_id=int(s.source_id), used=len(tid), transits=len(set(tid)))
    if result["used"] > s.n_win or result["transits"] > s.n_tr:
        raise ValueError("unexpected extra windows")
    gains = pd.DataFrame(dict(transit_id=tid))
    for width in (12, 8):
        out, gains[f"gain_{width}"] = refit(s, windows, width, retry, from_single)
        result.update(out)
    tr = gains.groupby("transit_id").sum()
    tr.to_csv(BASE / ("single_gains" if from_single else "retry_gains" if retry else "gains") / f"{s.source_id}.csv")
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", choices=["bright", "faint"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry", action="store_true", help="after ac8_flux.py, recheck both widths if either fit stalled or lost to a single star")
    parser.add_argument("--from-single", action="store_true", help="repeat the retries starting with single-star centroids")
    args = parser.parse_args()
    if args.from_single:
        args.retry = True
    os.environ["GAIA_OFFLINE"] = "1"
    if L.TIME_PER_CCD or os.environ.get("GAIA_RELEASE_LSF"):
        raise ValueError("use default empirical LSF settings")
    cat = pd.read_csv(BASE / "selection.csv", dtype={"tile": str, "matched_to": str}, float_precision="round_trip")
    if args.library:
        cat = cat[(cat.g < 11) == (args.library == "bright")]
    output = BASE / ("single" if args.from_single else "retry" if args.retry else "pairs")
    output.mkdir(exist_ok=True)
    (BASE / ("single_gains" if args.from_single else "retry_gains" if args.retry else "gains")).mkdir(exist_ok=True)
    todo = []
    for s in cat.itertuples():
        name = f"{s.source_id}.json"
        if (output / name).exists():
            continue
        retry = None
        if args.retry:
            prev = json.loads((BASE / "pairs" / name).read_text())
            if all(prev[f"status_{w}"] > 0 and prev[f"dchi2_win_{w}"] > 0 for w in (12, 8)):
                continue
            retry = prev, json.loads((BASE / "profiles" / name).read_text())
        todo.append((s, retry))
    todo = todo[:args.limit]
    print(f"{len(todo)} paired fits", flush=True)
    for i, (s, retry) in enumerate(todo, 1):
        dest = output / f"{s.source_id}.json"
        res = one(s, retry, args.from_single)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, allow_nan=False))
        tmp.replace(dest)
        print(i, s.source_id, s.group, res["seconds"], "s", "gain",
              round(res["dchi2_win_12"], 3), round(res["dchi2_win_8"], 3), flush=True)


if __name__ == "__main__":
    main()
