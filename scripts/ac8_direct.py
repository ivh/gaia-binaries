"""Resolve a joint fit worse than the fixed track by directly minimizing profiled chi2.
Run after both LM retries. Both widths are checked, and the LM solutions are retained.
"""
import json
import os

import numpy as np
from scipy.optimize import minimize

from ac8_refit import BASE, L, model, refit
from ac8_results import read


def direct(s, wins, width):
    name = f"{s.source_id}.json"
    retry = tuple(json.loads((BASE / d / name).read_text()) for d in ("pairs", "profiles"))
    which = getattr(s, f"fit_source_{width}")
    prior = refit(s, wins, width, None if which == "pairs" else retry, which == "single", return_centres=True)
    env, q = model(s, wins, width)
    n = len(wins)
    cold = env["window_chi2"](np.zeros(n), 0.)
    x0 = env["LAST"]["x0"].copy()
    warm = (env["window_model"](np.zeros(n), 0., x0_init=prior)**2 * env["W2"]).sum(axis=1)
    x0 = np.where(warm < cold, env["LAST"]["x0"], x0)

    def score(p):
        sep = env["sepv"](p)
        with np.errstate(divide="ignore", invalid="ignore"):
            cold = env["window_chi2"](sep, p[4])
            warm = env["window_model"](sep, p[4], x0_init=x0)
            return np.fmin(cold, (warm**2 * env["W2"]).sum(axis=1))

    single = score(q*0)
    print(s.source_id, width, "single chi2", single.sum(), "prior", getattr(s, f"single_{width}"), flush=True)
    fixed = score(q)
    # Include the single star and faint solutions on the same centroid branch.
    q[4] = min([q[4], getattr(s, f"flux_{width}"), q[4]/2, q[4]/4, q[4]/10, .0001],
               key=lambda f: score(np.r_[q[:4], f, q[5:]]).sum())
    step = np.array([1., 1., .5, .5, max(q[4]*.05, .001)] + ([.5, .5] if len(q)==7 else []))

    def cost(u):
        trial = q + u * step
        if not 0 <= trial[4] <= 1:
            return np.inf
        c = score(trial).sum()
        return c if np.isfinite(c) else np.inf

    result = minimize(cost, np.zeros(len(q)), method="Nelder-Mead",
                      options=dict(initial_simplex=np.vstack([np.zeros(len(q)), np.eye(len(q))]),
                                   maxiter=1000, xatol=.01, fatol=1.e-5*n))
    p = q + step*result.x
    chi = score(p)
    record = dict(chi2=chi.sum(), single=single.sum(), dchi2_win=(single-chi).mean(),
                  fixed_dchi2_win=(single-fixed).mean(), frac=1-chi.sum()/single.sum(),
                  redchi=chi.sum()/(16*n-len(q)), rho=np.hypot(*p[:2]), pa=np.degrees(np.arctan2(*p[:2]))%360,
                  f=p[4], dra=p[0], ddec=p[1], mu_ra=p[2], mu_dec=p[3],
                  nfev=int(result.nfev), status=int(result.success))
    if len(p)==7:
        record.update(acc_ra=p[5], acc_dec=p[6])
    print(s.source_id, width, result.message, result.nfev, record["dchi2_win"], record["f"], flush=True)
    env.clear()
    return {f"{k}_{width}": v for k,v in record.items()}


if __name__ == "__main__":
    os.environ["GAIA_OFFLINE"] = "1"
    d = read()
    folder = BASE / "direct"
    folder.mkdir(exist_ok=True)
    for s in d[~d.valid_pair].itertuples():
        wins = L.read_windows(BASE / "images" / f"{s.source_id}.parquet", ac_trim=2)
        out = dict(source_id=int(s.source_id), used=len(wins))
        for width in (12, 8):
            out.update(direct(s, wins, width))
        (folder/f"{s.source_id}.json").write_text(json.dumps(out, allow_nan=False))
