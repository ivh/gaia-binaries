"""Calibration of the errors of position and flux ratio in the catalogue (ingest.position_error, flux_error): the term that grows towards close and faint companions.

    uv run scripts/position_errors.py [ROOT]     # ROOT with fits/{lin,quad} of the SOAR stars, by default paths.FITS

Real pairs: SOAR speckle (selections/soar.ecsv, soar_close.ecsv), 13 ORB6 orbits and 71 pairs resolved by DR4. Per axis the variance is
(BOOT_FACTOR x formal)^2 + FLOOR^2 + s^2 with s = SYS (1+f)^2/(4f) (100 mas/rho)^SYS_POWER. An error of the width of the LSF changes rho^2 f/(1+f)^2 and gives this form
with a power of 1 as long as the pair is much closer than the width. Fitted by maximum likelihood with 4 % outliers. The speckle noise comes from repeated SOAR measurements
within three months (`speckle`): it grows from 1-2 mas for equal stars to 4-5 mas along the separation at 60-100 mas and 2 mag, and 8 mas below 60 mas. The injections (scripts/lsf_v2.py) serve as a lower limit:
their companions have the colour of the host and no orbital curvature.
The same term gives the error of f, tested on the injections and the DR4 pairs; the bands and errors of the SOAR magnitude differences (0.1-0.4 mag) are too different for a test.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import lsf_v2_eval as E  # noqa: E402
import soar  # noqa: E402
from blended_g import raw_dg  # noqa: E402
from ingest import BOOT_FACTOR, FLOOR, SYS, SYS_POWER, fits_table, flux_error  # noqa: E402
from paths import FITS  # noqa: E402
from paths import WIDE as WIDE_LIST  # noqa: E402

OUTLIERS, WIDE = 0.04, 40.0
SIG = {1: 1.517, 3: 3.44}  # radius that holds 68.3 and 99.7 % of a two-dimensional Gaussian
DM, SEP = (0.4, 1.1, 2.0, 3.5), (50, 80, 150)  # centres of the bins of speckle(), mag and mas


def tables():
    a, b = soar.vizier("soar155.tsv").assign(AJ=155), soar.vizier("soar158.tsv").assign(AJ=158)
    s = pd.concat([a.assign(dm=a["Dmag"]), b.assign(dm=b["Dm"])], ignore_index=True)
    for c in ("Epoch", "Sep", "PA", "dm", "recno"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    return s


def speckle(s):
    """Scatter of one SOAR measurement along and across the separation, from successive measurements within three months."""
    s = s[(s.Sep < 0.3) & s.Epoch.notna() & s.PA.notna()].copy()
    s["key"] = s.WDS.str.strip() + s.Disc.str.strip() + s.Comp.str.strip()
    s["x"], s["y"] = (1000 * s.Sep * k(np.radians(s.PA)) for k in (np.sin, np.cos))
    s = s.sort_values(["key", "Epoch"])
    n = s.shift(-1)
    k = (s.key == n.key) & (n.Epoch - s.Epoch < 0.25)
    s, n = s[k], n[k]
    q = np.where(np.hypot(n.x - s.x, n.y - s.y) <= np.hypot(n.x + s.x, n.y + s.y), 1, -1)
    r, t = split(q * n.x - s.x, q * n.y - s.y, s.x, s.y)
    sd = lambda v: 1.4826 * np.median(np.abs(v)) / np.sqrt(2)
    d = pd.DataFrame(dict(rad=r, tan=t, dm=pd.concat([s.dm, n.dm], axis=1).mean(axis=1), sep=500 * (s.Sep + n.Sep)))
    g = d.groupby([pd.cut(d.dm, [-0.1, 0.75, 1.5, 2.5, 6]), pd.cut(d.sep, [40, 60, 100, 250])], observed=False).agg(n=("rad", "size"), rad=("rad", sd), tan=("tan", sd))
    print("speckle noise [mas]")
    print(g.round(1).to_string())
    return {k: g[k].unstack().ffill().to_numpy(float) for k in ("rad", "tan")}  # no pair with the largest contrast below 60 mas: as in the bin before


def split(dx, dy, x, y):
    dx, dy, x, y = (np.asarray(v, float) for v in (dx, dy, x, y))
    r = np.hypot(x, y)
    return (dx * x + dy * y) / r, (dy * x - dx * y) / r


def frame(t, x, y, name, noise=(0.0, 0.0), motion=0.0):
    """Offsets along and across the true separation (nearer quadrant), formal error, variance of the comparison."""
    fx, fy = t["dra*"].to_numpy(float), t.ddec.to_numpy(float)
    if "px" in t:
        fx, fy = t.px.to_numpy(float), t.py.to_numpy(float)
    q = np.where(np.hypot(fx - x, fy - y) <= np.hypot(fx + x, fy + y), 1, -1)
    r, a = split(q * fx - x, q * fy - y, x, y)
    formal = np.sqrt((t["e_dra*"].to_numpy(float) ** 2 + t.e_ddec.to_numpy(float) ** 2) / 2)
    return pd.DataFrame(dict(set=name, rad=r, tan=a, f=t.f.to_numpy(float), rho=t.rho.to_numpy(float), formal=formal, vr=np.asarray(noise[0]) ** 2 + motion, vt=np.asarray(noise[1]) ** 2 + motion))


def soar_pairs(root, s, noise):
    sample = pd.concat([Table.read(x).to_pandas() for x in (soar.SAMPLE, soar.SAMPLE_CLOSE)])
    ids = sorted(set(sample.source_id))
    a, b = (fits_table(Path(root) / "fits" / m, ids)[0] for m in ("lin", "quad"))
    if Path(WIDE_LIST).exists():  # the wide refits replace the default ones, as in the catalogue
        rule = sorted(set(ids) & set(Table.read(WIDE_LIST)["source_id"].tolist()))
        for x, m in ((a, "lin"), (b, "quad")):
            w = fits_table(Path(root) / "fits_wide" / m, rule)[0]
            if len(w):
                x.loc[w.index, w.columns.intersection(x.columns)] = w[w.columns.intersection(x.columns)]
    i = a.index.intersection(b.index)
    a, b = a.loc[i], b.loc[i]
    quad = (a.chi2 - b.chi2) / a.n_win > 0.5
    o = pd.concat([a[~quad], b[quad]]).rename_axis("source_id").reset_index()
    t = sample.merge(o, on="source_id").merge(s[["AJ", "recno", "dm"]], on=["AJ", "recno"], how="left")
    ok = ((t.chi2_single - t.chi2) / t.n_win > 0.6) & (t.chi2 / t.dof < 1) & t["e_dra*"].notna() & t.e_ddec.notna() & t.rho.between(10, 260) & (t.rho_mas >= 40)
    t = t[ok].reset_index(drop=True)
    tau = (t.Epoch - t.tref).to_numpy(float)
    v = lambda c: t[c].fillna(0).to_numpy(float) if c in t else np.zeros(len(t))
    t["px"], t["py"] = (t[c] + v(f"mu_{m}") * tau + v(f"acc_{m}") * tau**2 / 2 for c, m in (("dra*", "ra*"), ("ddec", "dec")))
    q = np.c_[t.dm.fillna(-2.5 * np.log10(t.f)).clip(DM[0], DM[-1]), t.rho_mas.clip(SEP[0], SEP[-1])]
    noise = [RegularGridInterpolator((DM, SEP), noise[k])(q) for k in ("rad", "tan")]
    pa = np.radians(t.PA)
    return frame(t, t.rho_mas * np.sin(pa), t.rho_mas * np.cos(pa), "SOAR", noise, (BOOT_FACTOR * tau) ** 2 * (v("e_mu_ra*") ** 2 + v("e_mu_dec") ** 2) / 2)


def others(v="gvr"):
    t = E.load("orb6")
    t = t[(t.v == v) & t.name.isin(Table.read("data/calib_targets.ecsv")["source_id"].astype(str)) & ~t.orb6.str.contains("1320")]
    o = [frame(t, t.orb_dra.to_numpy(float), t.orb_ddec.to_numpy(float), "ORB6")]
    t = E.load("resolved")
    t = t[t.v == v]
    m = Table.read("selections/resolved_calib.ecsv").filled(0).to_pandas()
    m = m.set_index(m.target.astype(str)).loc[t.name]
    sg, tau = np.where(m.index == m.source_id.astype(str), 1, -1), t.tref.to_numpy(float) - 2017.5
    x = sg * (m.ra_diff * np.cos(np.radians(m.dec_primary)) * 3.6e6 + m.pmra_diff * tau + m.acceleration_ra_diff * tau**2 / 2)
    y = sg * (m.dec_diff * 3.6e6 + m.pmdec_diff * tau + m.acceleration_dec_diff * tau**2 / 2)
    return pd.concat([*o, frame(t, x.to_numpy(), y.to_numpy(), "DR4", (0.24, 0.24))])


def injected(v="gvr"):
    o = []
    for h in "ab":
        t = E.load(f"inject_{h}")
        t = t[t.v == v].reset_index(drop=True)
        k = Table.read(E.FITS / f"inject_{h}/truth.ecsv").to_pandas().set_index("name").loc[t.name]
        o.append(frame(t, k.dra.to_numpy(), k.ddec.to_numpy(), "injected").assign(gain=t.gain))
    o = pd.concat(o)
    return o[(o.gain > 0.6) & o.formal.notna() & (o.f > 0.008) & o.rho.between(10, 260)].drop(columns="gain")


def variance(d, amplitude, power):
    s = amplitude * (1 + d.f) ** 2 / (4 * d.f) * (100 / d.rho) ** power
    return ((BOOT_FACTOR * d.formal) ** 2 + FLOOR**2 + s**2).to_numpy()


def cost(d, v):
    a, b = v + d.vr.to_numpy(), v + d.vt.to_numpy()
    r, t = d.rad.to_numpy() ** 2, d.tan.to_numpy() ** 2
    return -np.log((1 - OUTLIERS) * np.exp(-(r / a + t / b) / 2) / np.sqrt(a * b) + OUTLIERS * np.exp(-(r + t) / 2 / WIDE**2) / WIDE**2).sum()


def fit(d):
    p = minimize(lambda p: cost(d, variance(d, np.exp(p[0]), p[1])), [0, 1.5], method="Nelder-Mead").x
    return np.exp(p[0]), p[1]


def coverage(d, amplitude, power):
    v = variance(d, amplitude, power)
    z = np.sqrt(d.rad**2 / (v + d.vr) + d.tan**2 / (v + d.vt))
    return z.groupby([d.set, pd.cut(d.f, [0, 0.1, 0.3, 1]), pd.cut(d.rho, [0, 60, 100, 150, 260])], observed=True).apply(
        lambda x: f"{100 * (x < SIG[1]).mean():.0f}/{100 * (x < SIG[3]).mean():.0f} ({len(x)})").unstack().fillna("")


def flux_ratios(v="gvr"):
    """Coverage of the errors of f [%]: bootstrap factor alone, and with the further terms. Injected companions placed within 30 % of the true separation."""
    o = []
    for h in "ab":
        t = E.load(f"inject_{h}")
        t = t[t.v == v].reset_index(drop=True)
        k = Table.read(E.FITS / f"inject_{h}/truth.ecsv").to_pandas().set_index("name").loc[t.name]
        near = (t.gain > 0.6).to_numpy() & (E.offsets(t, k.dra.to_numpy(), k.ddec.to_numpy()).dpos < 0.3 * k.rho.to_numpy()).to_numpy()
        o.append(t[near].assign(true=k.f.to_numpy()[near], set="injected"))
    t = E.load("resolved")
    t = t[t.v == v]
    m = Table.read(E.ROOT / "selections/resolved_calib.ecsv").filled(0).to_pandas()
    o.append(t.assign(true=10 ** (-0.4 * np.abs(raw_dg(m.set_index(m.target.astype(str)).loc[t.name]))), set="DR4"))
    d = pd.concat(o)
    d = d[d.e_f.notna() & (d.f > 0.008) & d.rho.between(15, 260)]
    x, by = (d.f - d.true).abs(), [d.set, pd.cut(d.f, [0, 0.1, 0.3, 0.6, 1]), pd.cut(d.rho, [15, 40, 60, 100, 260])]
    for lab, e in (("4.1 x formal", BOOT_FACTOR * d.e_f), ("adopted", flux_error(d.e_f, d.rho, d.f))):
        print(f"\nflux ratio within 1/3 sigma [%] (number of pairs), {lab}")
        print((x / e).groupby(by, observed=True).apply(lambda q: f"{100 * (q < 1).mean():.0f}/{100 * (q < 3).mean():.0f} ({len(q)})").unstack().fillna("").to_string())


if __name__ == "__main__":
    s = tables()
    noise = speckle(s)
    real, inj = pd.concat([soar_pairs(sys.argv[1] if len(sys.argv) > 1 else FITS, s, noise), others()], ignore_index=True), injected()
    print("\npairs:", real.set.value_counts().to_dict(), "injected:", len(inj))
    rng = np.random.default_rng(1)
    b = np.array([fit(real.iloc[rng.integers(0, len(real), len(real))]) for _ in range(60)])
    p = fit(real)
    print(f"fit: SYS {p[0]:.2f} +- {b[:, 0].std():.2f} mas, SYS_POWER {p[1]:.2f} +- {b[:, 1].std():.2f}; -ln L {cost(real, variance(real, *p)):.1f}, adopted ({SYS}, {SYS_POWER}) "
          f"{cost(real, variance(real, SYS, SYS_POWER)):.1f}, without the term {cost(real, variance(real, 0, 1)):.1f}")
    for lab, q in (("without the term", (0, 1)), ("adopted", (SYS, SYS_POWER))):
        print(f"\nwithin 1/3 sigma [%] (number of pairs), {lab}, against f and separation")
        print(coverage(pd.concat([real, inj]), *q).to_string())
    flux_ratios()
