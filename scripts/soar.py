"""SOAR comparison for results_figs.py. To regenerate the frozen inputs only:

    uv run scripts/soar.py fetch   # VizieR tables into data/soar/ (also step `soar` of fetch_inputs.py)
    uv run scripts/soar.py         # selections/soar.ecsv and selections/soar_close.ecsv

The tables are soar155.tsv (J/AJ/155/235, table 3) and soar158.tsv (J/AJ/158/48, table 2), both -out.all,
and hip2.tsv (I/311/hip2, HIP,RArad,DErad,pmRA,pmDE,Hpmag,Plx in degrees and mas/yr).
soar.ecsv holds one SOAR companion per target at 40-250 mas (the main test), soar_close.ecsv one below 40 mas
(the near-floor test). The paper build uses these two files and needs no downloads.
"""

import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table

from paths import CATALOGUE

SAMPLE = Path("selections/soar.ecsv")
SAMPLE_CLOSE = Path("selections/soar_close.ecsv")
VIZIER = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source="
TABLES = {"soar155.tsv": "J%2fAJ%2f155%2f235&-out.all&-out.max=unlimited",
          "soar158.tsv": "J%2fAJ%2f158%2f48&-out.all&-out.max=unlimited",
          "hip2.tsv": "I%2f311%2fhip2&-out=HIP%2cRArad%2cDErad%2cpmRA%2cpmDE%2cHpmag%2cPlx&-out.max=unlimited"}


def fetch():
    out = Path("data/soar")
    out.mkdir(parents=True, exist_ok=True)
    for name, query in TABLES.items():
        req = urllib.request.Request(VIZIER + query, headers={"User-Agent": "gaia-pairs-pipeline"})
        with urllib.request.urlopen(req, timeout=600) as r:
            (out / name).write_bytes(r.read())
        print(f"{out / name}")


def vizier(name):
    lines = (Path("data/soar") / name).read_text().split("#Table")[1].splitlines()
    rows = [line for line in lines[1:] if line and not line.startswith("#")]
    return pd.read_csv(io.StringIO("\n".join([rows[0], *rows[3:]])), sep="\t", keep_default_na=False)


def positions(ra, dec, pmra, pmdec, years):
    return SkyCoord(ra + years * pmra / (3.6e6 * np.cos(np.radians(dec))),
                    dec + years * pmdec / 3.6e6, unit="deg")


def select(targets, lo=40, hi=250):
    """One SOAR companion per target with lo <= rho <= hi (hi exclusive if below the main range)."""
    a = vizier("soar155.tsv").rename(columns={"_RA": "RAJ2000", "_DE": "DEJ2000"})
    b = vizier("soar158.tsv")
    s = pd.concat([a.assign(AJ=155), b.assign(AJ=158)], ignore_index=True)
    for col in ["WDS", "Disc", "Comp", "OName", "Filt"]:
        s[col] = s[col].str.strip()
    s = s[(s.Comp.eq("") | s.Comp.str.startswith("A")) & s.Epoch.between(2016, 2019, inclusive="left")].copy()
    s["HIP"] = s.OName.str.extract(r"^HIP\s*(\d+)", expand=False)
    s["HIP"] = s.HIP.fillna(s.groupby("WDS").HIP.transform("first")).fillna("0").astype(int)
    s["designation"] = s.Disc.str.replace(" ", "") + s.Comp
    s.loc[s.WDS == "07250+0406", "designation"] = "TOK711"  # also listed as HIP 35986
    s["rho_mas"] = (1000 * s.Sep).round(1)
    s["dt"] = (s.Epoch - 2017.5).abs()
    # Ties in epoch keep the first filter in table order. Choose the companion
    # without using the separation, orientation or quality of the Gaia fit.
    s = s.sort_values("dt", kind="stable").drop_duplicates(["WDS", "HIP", "designation"])
    s = s[s.rho_mas.between(lo, hi, inclusive="both" if hi > 40 else "left")]
    s = s.sort_values("rho_mas").drop_duplicates(["WDS", "HIP"])
    hip = vizier("hip2.tsv").set_index("HIP").apply(pd.to_numeric, errors="coerce")
    s = s.join(hip, on="HIP")
    parts = []
    for has_hip, group in s.groupby(s[["RArad", "DErad", "pmRA", "pmDE"]].notna().all(axis=1)):
        if has_hip:
            ref = positions(group.RArad, group.DErad, group.pmRA, group.pmDE, 2017.5 - 1991.25)
            gaia = SkyCoord(targets.ra, targets.dec, unit="deg")
        else:
            ref = SkyCoord(group.RAJ2000, group.DEJ2000, unit="deg")
            gaia = positions(targets.ra, targets.dec, targets.pmra.fillna(0), targets.pmdec.fillna(0), -17.5)
        index, dist, _ = ref.match_to_catalog_sky(gaia)
        group = group.assign(source_id=targets.source_id.to_numpy()[index], offset_arcsec=dist.arcsec,
                             reference="HIP" if has_hip else "J2000")
        ok = group.offset_arcsec < 2
        if has_hip:
            ok &= targets.g.to_numpy()[index] < group.Hpmag + 2.5
        parts.append(group[ok])
    out = pd.concat(parts).sort_values("WDS")
    assert out.source_id.is_unique
    cols = ["source_id", "WDS", "Disc", "Comp", "AJ", "recno", "Epoch", "Filt", "rho_mas",
            "PA", "HIP", "reference", "offset_arcsec"]
    return out[cols].round({"offset_arcsec": 5})


def compare(d):
    """Vector residuals with the speckle quadrant ambiguity, with and without motion."""
    tau = d.Epoch - d.tref
    east = d.rho_mas * np.sin(np.deg2rad(d.PA))
    north = d.rho_mas * np.cos(np.deg2rad(d.PA))

    def difference(x, y):
        return np.minimum(np.hypot(x - east, y - north), np.hypot(x + east, y + north))

    x = d.dra + d.mu_ra * tau + 0.5 * d.acc_ra.where(d.model == "quad", 0) * tau**2
    y = d.ddec + d.mu_dec * tau + 0.5 * d.acc_dec.where(d.model == "quad", 0) * tau**2
    return d.assign(residual=difference(x, y), static=difference(d.dra, d.ddec),
                    poor=d.warn.fillna("").str.contains("poor_fit"))


def validation(targets):
    sample = Table.read(SAMPLE).to_pandas()
    cols = ["source_id", "cls", "tref", "dra", "ddec", "mu_ra", "mu_dec", "acc_ra", "acc_dec", "model", "warn"]
    d = compare(sample.merge(targets[cols], on="source_id", validate="one_to_one"))
    pairs = d[d.cls == "pair"]
    if not np.isfinite(pairs[["static", "residual"]]).all().all():
        raise ValueError("Non-finite SOAR comparison")
    previous = set()
    for name in ("pilot_targets", "calib_targets", "faint_orb6", "resolved_calib"):
        ids = Table.read(f"selections/{name}.ecsv")
        previous.update(ids["target" if name == "resolved_calib" else "source_id"])

    def summary(group):
        if group.empty:
            return {"n": 0}
        return dict(n=len(group), median_mas=round(float(group.residual.median()), 3),
                    within20=int((group.residual < 20).sum()))

    def floor(group):
        return {**summary(group), "rho_fit_median": round(float(group.rho.median()), 1)} if len(group) else {"n": 0}

    close = Table.read(SAMPLE_CLOSE).to_pandas()
    c = compare(close.merge(targets[cols + ["rho"]], on="source_id", validate="one_to_one"))
    d40 = d.merge(targets[["source_id", "rho"]], on="source_id")

    stats = dict(classes=d.cls.value_counts().to_dict(), main=summary(pairs),
                 below150=summary(pairs[pairs.rho_mas < 150]), near_floor=summary(d[d.cls == "near_floor"]),
                 poor=summary(pairs[pairs.poor]), other=summary(pairs[~pairs.poor]),
                 excluding_pilot_calibration=summary(pairs[~pairs.source_id.isin(previous)]),
                 static_median_mas=round(float(pairs.static.median()), 3) if len(pairs) else None,
                 improved=int((pairs.residual < pairs.static).sum()),
                 floor_test=dict(soar_below40=dict(classes=c.cls.value_counts().to_dict(),
                                                   near_floor=floor(c[c.cls == "near_floor"]), pair=floor(c[c.cls == "pair"])),
                                 soar_40_60=dict(near_floor=floor(d40[(d40.cls == "near_floor") & (d40.rho_mas < 60)]),
                                                 pair=floor(d40[(d40.cls == "pair") & (d40.rho_mas < 60)]))))
    return pairs, stats


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
        sys.exit()
    cat = pd.read_parquet(f"{CATALOGUE}/fullrun.parquet",
                          columns=["source_id", "status", "g", "ra", "dec", "pmra", "pmdec"])
    for path, lo, hi in ((SAMPLE, 40, 250), (SAMPLE_CLOSE, 0, 40)):
        table = Table.from_pandas(select(cat[cat.status == "ok"], lo, hi))
        table["rho_mas"].unit = "mas"
        table["PA"].unit = "deg"
        table["offset_arcsec"].unit = "arcsec"
        table.write(path, overwrite=True)
        print(f"{len(table)} targets in {path}")
