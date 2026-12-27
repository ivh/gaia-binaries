"""Are the pairs that a pooled null sample would add real? Same test as null_refit.py, on a sample of them.

    uv run scripts/gained_refit.py select   # -> selections/gained_refit.ecsv
    uv run scripts/gained_refit.py run [-j 3]   # images from our mirror, fits; can be repeated
    uv run scripts/gained_refit.py eval

Pooled map: NSS nulls without those whose companion stays (null_refit.py), and the low-RUWE stars of the control sample. kind: gained = random pairs accepted
by it but not by the map of the NSS nulls; low = the nearest low-RUWE star to each of the first ones in (G, rho, f, gain), i.e. false alarms; inject =
companions with the G, rho and f of random gained pairs, put into other low-RUWE stars at random position angle: how often a real one stays. Of these only
the ones count that are gained by their v1 fit. The halves of the mission are fitted only where v1 and v2 agree, as the others cannot stay.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import lsf as L  # noqa: E402
import null_compare as NC  # noqa: E402
import null_refit as R  # noqa: E402
import qvalue as Q  # noqa: E402

ROOT = R.ROOT
OUT, DATA = ROOT / "selections/gained_refit.ecsv", ROOT / "data/gained_refit"
N, SEED = {"gained": 200, "low": 150, "inject": 240}, 7


def maps():
    cat, low = NC.load(ROOT / "data/catalogue/fullrun.parquet", ROOT / "data/catalogue/control.parquet")
    nss, s = Q.null_mask(cat), R.table()
    real = cat["source_id"].isin(s.index[(s["kind"] == "nss") & s["stays"]]).to_numpy()
    m = [{k: (v, Q.G_EDGES[k]) for k, v in Q.make(cat, null=n, extra=e).items()} for n, e in ((nss, None), (nss & ~real, low))]
    return cat, low, nss, m


def is_gained(m, t):
    q = [Q.qvalues(x, t["g"], t["rho"], t["f"], t["dchi2_win"]) for x in m]
    return (q[0] >= NC.Q_DET) & (q[1] < NC.Q_DET) & t["rho"].between(NC.NEAR_FLOOR_RHO, NC.PAIR_MAX).to_numpy()


def select():
    from null_sample import used_stars
    cat, low, nss, m = maps()
    rng = np.random.default_rng(SEED)
    pool = cat[((cat["status"] == "ok") & (cat["flag"].fillna("") == "")).to_numpy() & ~nss & is_gained(m, cat)]
    pool = pool.iloc[rng.permutation(len(pool))]
    o = [pool[:N["gained"]].assign(kind="gained")]
    x = lambda t: np.c_[t["g"], np.log10(t["rho"].clip(1, 1000)), np.log10(t["f"].clip(1e-4, 1)), np.log10(t["dchi2_win"].clip(1e-3))].astype(float) / R.SCALE  # noqa: E731
    stars = low[(low["g"] >= 5.6) & ~low["source_id"].isin(used_stars(["null_refit"]))]
    X, free, idx = x(stars), np.ones(len(stars), bool), []
    for r in x(o[0][:N["low"]]):
        i = int(np.where(free, ((X - r) ** 2).sum(1), np.inf).argmin()); free[i] = False; idx.append(i)
    o.append(stars.iloc[idx].assign(kind="low"))
    tpl = pool[N["gained"]:N["gained"] + N["inject"]]
    tpl, idx = tpl[tpl["g"] >= 5.6], []
    for r in tpl.itertuples():  # host: random among the 30 nearest in G
        d = np.where(free & (stars["q"] > 0.3).to_numpy(), np.abs(stars["g"] - r.g), np.inf)
        i = int(rng.choice(np.argsort(d)[:30])); free[i] = False; idx.append(i)
    h, pa, mu, mpa = stars.iloc[idx].copy(), rng.uniform(0, 2 * np.pi, len(tpl)), rng.uniform(0, 4, len(tpl)), rng.uniform(0, 2 * np.pi, len(tpl))
    h["in_ra"], h["in_dec"] = tpl["rho"].to_numpy() * np.sin(pa), tpl["rho"].to_numpy() * np.cos(pa)
    h["in_mra"], h["in_mdec"], h["in_f"], h["wide"] = mu * np.sin(mpa), mu * np.cos(mpa), tpl["f"].to_numpy(), tpl["wide"].to_numpy()
    o.append(h.assign(kind="inject"))
    o = pd.concat(o)[["kind", *R.KEEP, "in_ra", "in_dec", "in_mra", "in_mdec", "in_f"]].reset_index(drop=True)
    for c in ("wide", "nss_type"):
        o[c] = o[c].fillna("").astype(str)
    print(len(pool), "gained pairs in all;", o.groupby("kind").size().to_dict())
    print(o.groupby("kind")[["g", "rho", "f", "dchi2_win", "in_f"]].median().round(3).to_string())
    Table.from_pandas(o).write(OUT, overwrite=True)


def fit(s, part, j, v1=False):
    """v1 fits only for the injections: the others have them in the catalogue"""
    import fit_jobs
    os.environ.pop("GAIA_RELEASE_LSF", None)
    if v1:
        os.environ["GAIA_RELEASE_LSF"] = str(ROOT / "lsf")
    cache, jobs = fit_jobs.colours(), []
    for r in s.itertuples():
        base = DATA / ("v1" if v1 else part)
        dirs = {m: base / m for m in ("lin", "quad")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        due = {m: d for m, d in dirs.items() if not (d / f"{r.Index}_joint.ecsv").exists()}
        lib = ROOT / "data/epoch_image" / ("templates_all" if r.g < 11 else "templates_faint_all")
        extra = ["--noplot"] + (["--wide"] if r.wide else [])
        if r.kind == "inject":
            extra += ["--inject", *(f"{v:.6f}" for v in (r.in_ra, r.in_dec, r.in_mra, r.in_mdec, r.in_f)), str(lib)]
        if due:
            jobs.append((DATA / part / f"images/{r.Index}.parquet", lib, due, extra, r.Index))
    t0 = time.time()
    with ThreadPoolExecutor(j) as ex:
        bad = [str(x[0]) for x, code in zip(jobs, ex.map(lambda x: fit_jobs.run(*x, cache), jobs)) if code]
    os.environ.pop("GAIA_RELEASE_LSF", None)
    print(f"{'v1' if v1 else part}: {len(jobs)} fits, {time.time() - t0:.0f} s, failed {bad}", flush=True)


def fits(part, s, v1=False):
    p = R.read_fits(DATA / ("v1" if v1 else part), s.index)
    inj = p.index[s.loc[p.index, "kind"] == "inject"]
    # injections are fitted at 2017.5; compare them at the mean epoch of the data like the others
    tid = [pq.read_table(DATA / part / f"images/{i}.parquet", columns=["transit_id"])["transit_id"].to_numpy() for i in inj]
    dt = np.array([np.mean([L.transit_year(x) for x in t if L.transit_rev(x) >= L.REV_MIN]) - 2017.5 for t in tid])
    for a in ("ra", "dec"):
        p.loc[inj, a] += p.loc[inj, "m" + a] * dt + p.loc[inj, "a" + a] * dt ** 2 / 2
        p.loc[inj, "m" + a] += p.loc[inj, "a" + a] * dt
    p.loc[inj, "t"] += dt
    return p


def judge(s):
    """v1 values, whether v2 agrees, and for injections whether v1 finds a gained pair"""
    s = s.copy()
    v1, v2 = fits("all", s[s["kind"] == "inject"], v1=True), fits("all", s)
    s["ra"], s["dec"], s["mra"], s["mdec"], s["t"] = (s[c] for c in ("dra", "ddec", "mu_ra", "mu_dec", "tref"))
    s.loc[v1.index, ["ra", "dec", "mra", "mdec", "t", "f", "rho", "dchi2_win"]] = v1[["ra", "dec", "mra", "mdec", "t", "f", "rho", "gain"]].to_numpy()
    s = s.loc[v2.index]
    s["counts"] = is_gained(maps()[3], s) | (s["kind"] != "inject")
    s["d_v2"], ff = R.shift(s, v2, v2)
    s["gain2"], s["rho2"], s["f2"] = v2["gain"], v2["rho"], v2["f"]
    s["stays_v2"] = (s["d_v2"] < R.NEAR) & ff & (s["gain2"] > 0.5 * s["dchi2_win"])
    return s, v2


def sample():
    return Table.read(OUT).to_pandas().set_index("source_id")


def run(j):
    from full_run import from_mirror
    s = sample()
    with ThreadPoolExecutor(4) as ex:
        bad = sum(ex.map(lambda r: from_mirror(str(r.tile), [r.Index], DATA / "all/images"), s.itertuples()), [])
    print("missing images:", bad, flush=True)
    s = s.drop(index=bad)
    fit(s[s["kind"] == "inject"], "all", j, v1=True)
    v1 = fits("all", s[s["kind"] == "inject"], v1=True)
    t = s.loc[v1.index].assign(rho=v1["rho"], f=v1["f"], dchi2_win=v1["gain"])
    t = t.index[is_gained(maps()[3], t)]
    print(f"injections that v1 turns into gained pairs: {len(t)} of {len(v1)}", flush=True)
    s = s[(s["kind"] != "inject") | s.index.isin(t)]
    fit(s, "all", j)
    g, _ = judge(s)
    s = s.loc[g.index[g["stays_v2"]]]
    for i in s.index:
        if not (DATA / f"second/images/{i}.parquet").exists():
            R.split(DATA / f"all/images/{i}.parquet", DATA)
    for part in ("first", "second"):
        fit(s, part, j)


def table():
    s, v2 = judge(sample())
    s = s[s["counts"]]
    a, b = (fits(p, s[s["stays_v2"]]) for p in ("first", "second"))
    i = a.index.intersection(b.index)
    d, ff = R.shift(a.loc[i], b.loc[i], v2.loc[i])
    s["stays"] = False
    s.loc[i, "d_half"] = d
    s.loc[i, "stays"] = (d < R.NEAR) & ff
    return s


def evaluate():
    s = table()
    rng = np.random.default_rng(1)
    for name, m in (("all", s["g"] > 0), ("G < 11", s["g"] < 11), ("G >= 11", s["g"] >= 11), ("f < 0.03", s["f"] < 0.03), ("f >= 0.03", s["f"] >= 0.03)):
        v = {k: s[m & (s["kind"] == k)] for k in N}
        print(f"\n{name}")
        print(pd.DataFrame({k: dict(n=len(x), gain=x.dchi2_win.median(), rho=x.rho.median(), f=x.f.median(), stays_v2=x.stays_v2.mean(), stays=x.stays.mean(),
                                    n_stays=x.stays.sum()) for k, x in v.items()}).T.round(3).to_string())
        y = {k: x["stays"].to_numpy(float) for k, x in v.items()}
        if min(map(len, y.values())) < 5:
            continue
        share = lambda y: (y["gained"].mean() - y["low"].mean()) / (y["inject"].mean() - y["low"].mean())  # noqa: E731
        b = [share({k: rng.choice(x, len(x)) for k, x in y.items()}) for _ in range(4000)]
        print(f"real share of the gained pairs {share(y):.2f}  [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[3]) if "-j" in sys.argv else 3)
    else:
        {"select": select, "eval": evaluate}[sys.argv[1]]()
