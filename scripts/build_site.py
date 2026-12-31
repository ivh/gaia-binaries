"""Build the data part of the static catalogue website in html/ from the ingested catalogue.

    uv run scripts/build_site.py CATALOGUE.parquet [--site html] [--code-version HASH] [--shard 500]

Writes html/data/meta.json, html/data/col/<name>.<f32|u8|i64> (one binary column per file for the fitted
sources, loaded lazily by the explorer), html/data/src/<k>.json (all columns of all targets, sorted by
source_id, for the source pages), html/download/ and html/vendor/plotly.min.js (fetched once).
The pages (html/*.html, js/, css/) are versioned; everything this script writes is not. meta.json records the md5 of both
catalogue files, which make_release.py compares with the catalogue it packs.
Test locally with `cd html && python3 -m http.server` (ES modules and fetch() do not work from file://). Source pages load residual maps
from plots_v2/<sid>.rmap (scripts/site_plots.py) at view time. The data of version 1 move to html/data_v1/. The build does not need the images.
"""
import argparse
import datetime
import hashlib
import json
import shutil
import sqlite3
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import qvalue  # noqa: E402
from qvalue import BAD_MAX  # noqa: E402
from paths import CATALOGUE  # noqa: E402
from ingest import (BOOT_FACTOR, FLOOR, NEAR_NEIGHBOUR, PAIR_MAX, POOR_FIT, Q_DET, Q_MAP, RED_BPRP, SYS, SYS_POWER)  # noqa: E402

# name, label, unit, description, decimals; order = order in the explorer menus
COLUMNS = [
    ("g", "G", "mag", "Gaia G magnitude (target list)", 2),
    ("bp_rp", "BP−RP", "mag", "colour used for the LSF colour term (NaN: fitted without it)", 2),
    ("ruwe", "RUWE", "", "renormalised unit weight error", 2),
    ("hamp", "IPD harmonic amp.", "", "ipd_gof_harmonic_amplitude", 3),
    ("hamp_rel", "hamp / p90", "", "hamp relative to the 90th percentile of single stars at the same |β|, G", 2),
    ("mp", "multi-peak %", "%", "ipd_frac_multi_peak", 0),
    ("ecl_lat", "ecliptic lat. β", "deg", "ecliptic latitude", 1),
    ("abs_g", "M_G", "mag", "G + 5 log10(parallax / 100 mas); no extinction correction", 2),
    ("parallax", "parallax", "mas", "gaia_source parallax (NaN for NSS solutions without one)", 3),
    ("rho", "ρ", "mas", "separation at tref (chosen model)", 1),
    ("e_rho", "σ(ρ)", "mas", f"recipe error: {BOOT_FACTOR} × formal ⊕ {FLOOR} mas ⊕ {SYS} mas × (1+f)²/4f × (100 mas/ρ)^{SYS_POWER} per axis", 1),
    ("pa", "PA", "deg", "position angle of the fainter component, N through E", 1),
    ("f", "f", "", "flux ratio in G (≤ 1)", 3),
    ("dG", "ΔG", "mag", "−2.5 log10 f", 2),
    ("sep_au", "ρ/ϖ", "au", "projected separation ρ / parallax", 1),
    ("dchi2_win", "Δχ²/N_win", "", "(χ² single − χ² pair) / number of windows: detection strength", 2),
    ("q", "q", "", f"false-discovery q-value near this G, ρ, f and Δχ²/N_win (from in-sample nulls); q threshold < {Q_DET}", 4),
    ("thr_det", "old threshold", "", "previous rule: threshold on Δχ²/N_win for this G and fitted f (0.5 % false alarms among in-sample nulls)", 2),
    ("quad_gain_win", "quad gain", "", "(χ² lin − χ² quad) / N_win; quad chosen if > 0.5", 2),
    ("mirror_dchi2_win", "mirror Δχ²/N_win", "", "χ² penalty of the opposite orientation per window", 2),
    ("mu_rel", "|μ_rel|", "mas/yr", "relative motion", 2),
    ("acc_rel", "|a_rel|", "mas/yr²", "relative acceleration (quadratic model only)", 2),
    ("lq_dpos", "|Δpos| lin−quad", "mas", "distance between the positions of the two models at tref", 1),
    ("quad_acc_angle", "accel. angle", "deg", "quadratic model: angle between a_rel and the direction to the primary (Kepler: 0)", 0),
    ("quad_acc_tan_sig", "a_tan/σ", "", "quadratic model: acceleration perpendicular to the separation, in units of its error (Kepler: ~0)", 1),
    ("quad_mdyn_min", "M_min(a)", "M☉", "quadratic model: smallest total mass giving |a_rel| at r = ρ (from the parallax)", 1),
    ("n_tr", "N_transits", "", "transits used", 0),
    ("n_win", "N_windows", "", "AF windows used", 0),
    ("ra", "RA", "deg", "", 6),
    ("dec", "Dec", "deg", "", 6),
]
CLASSES = [("pair", "pair (40 ≤ ρ ≤ 250 mas)"), ("near_floor", "pair near floor (ρ < 40 mas)"), ("null", "no detection"),
           ("suspect", "suspect (see flag)")]
MODELS = ["lin", "quad"]
PLOTLY = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@3.7.0/plotly.min.js"
DET = dict(f_faint=0.1, quad=0.5, near_floor=40.0, boot=BOOT_FACTOR, floor=FLOOR, sys=SYS, sys_power=SYS_POWER, faint_close=60.0, faint_wide=150.0,
           faint_wide_f=0.06, q_det=Q_DET, pair_max=PAIR_MAX, poor_fit=POOR_FIT, bad_max=100 * BAD_MAX, neighbour=NEAR_NEIGHBOUR / 1000)
QM = qvalue.load(Q_MAP)


def completeness(path, hosts):
    e = Table.read(path)
    e = e[e["f_t"] > 0]
    hg = {int(r["source_id"]): float(r["g"]) for r in Table.read(hosts)}
    det = qvalue.qvalues(QM, [hg[int(h)] for h in e["host"]], e["rho"], e["f"], e["det"]) < Q_DET
    rho, f = np.round(np.asarray(e["rho_t"]), 3), np.asarray(e["f_t"])
    R, F = np.unique(rho), np.unique(f)
    frac = [[float(np.mean(det[(rho == r) & (f == ff)])) if np.any((rho == r) & (f == ff)) else None for r in R] for ff in F]
    n = int(np.sum((rho == R[0]) & (f == F[0])))
    return dict(rho=R.tolist(), f=F.tolist(), frac=frac, n_per_cell=n, source=str(path))


def det_summary(ok):
    """per library: targets, detected, in-sample nulls and how many of them are detected."""
    null = qvalue.null_mask(ok)
    out = []
    for lib, m in (("G < 11", ok["g"] < 11), ("G ≥ 11", ok["g"] >= 11)):
        m = m.to_numpy(bool)
        out.append(dict(lib=lib, n=int(m.sum()), det=int(ok["detected"][m].sum()), n_null=int(null[m].sum()),
                        null_det=int((null & m & ok["detected"].to_numpy(bool)).sum())))
    return out


def clean(v, nd):
    if v is pd.NA:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), nd)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_v1(site):
    """The star pages can also show version 1 (html/js/common.js, VERSIONS). Its build has no version in meta.json: put it aside before the first build of version 2."""
    old, new = site / "data", site / "data_v1"
    if new.exists() or not (old / "meta.json").exists():
        return
    meta = json.loads((old / "meta.json").read_text())
    if "version" in meta:
        sys.exit(f"{new} is missing and {old} is no longer version 1: restore it from the web server")
    part = site / "data_v1.part"
    shutil.rmtree(part, ignore_errors=True)
    shutil.copytree(old / "src", part / "src")
    meta["rules"]["red_lpv"] = True  # its rule for red stars held for long-period variables too
    (part / "meta.json").write_text(json.dumps(meta, indent=1))
    part.rename(new)
    print(f"version 1 kept in {new}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("catalogue"); ap.add_argument("--site", default="html")
    ap.add_argument("--control", default=f"{CATALOGUE}/control.parquet", help="1 %% control sample, shown as a second sample")
    ap.add_argument("--code-version", default="unknown"); ap.add_argument("--shard", type=int, default=500)
    a = ap.parse_args()
    site = Path(a.site); data = site / "data"
    archive_v1(site)
    for d in ("col", "src"):
        shutil.rmtree(data / d, ignore_errors=True); (data / d).mkdir(parents=True)

    vendor = site / "vendor" / "plotly.min.js"
    if not vendor.exists():
        vendor.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PLOTLY, vendor)

    cat = pd.read_parquet(a.catalogue).sort_values("source_id").reset_index(drop=True)
    # sample: bit 0 target, bit 1 control (1 % random, no selection); stars in both keep their target fits
    cat["sample"] = np.uint8(1)
    ctl = pd.read_parquet(a.control) if Path(a.control).exists() else cat.iloc[:0]
    cat.loc[cat["source_id"].isin(ctl["source_id"][ctl["status"] == "ok"]), "sample"] = np.uint8(3)
    ctl_only = ctl[~ctl["source_id"].isin(cat["source_id"])].assign(sample=np.uint8(2))
    allc = pd.concat([cat, ctl_only], ignore_index=True).sort_values("source_id").reset_index(drop=True)
    ok = allc[allc["status"] == "ok"].reset_index(drop=True)
    tok = ok[(ok["sample"] & 1) == 1]
    ok["source_id"].to_numpy(np.int64).tofile(data / "col" / "source_id.i64")
    for name, *_ in COLUMNS:
        ok[name].to_numpy(np.float32, na_value=np.nan).tofile(data / "col" / f"{name}.f32")
    codes = {c: k for k, (c, _) in enumerate(CLASSES)}
    # Group excluded fits with non-detections in the explorer only.
    codes["outside_range"] = codes["null"]
    ok["cls"].map(codes).to_numpy(np.uint8).tofile(data / "col" / "cls.u8")
    ok["model"].map({m: k for k, m in enumerate(MODELS)}).to_numpy(np.uint8).tofile(data / "col" / "model.u8")
    ok["sample"].to_numpy(np.uint8).tofile(data / "col" / "sample.u8")

    # per-source shards (all targets), rows as arrays with one header per shard
    nd = {name: d for name, *_, d in COLUMNS}
    nd["q"] = 6  # enough to tell detections just below the cut from the cut itself
    cols = [c for c in allc.columns]
    first = []
    for k, lo in enumerate(range(0, len(allc), a.shard)):
        part = allc.iloc[lo:lo + a.shard]
        rows = [[clean(v, nd.get(c, 4)) for c, v in zip(cols, r)] for r in part.itertuples(index=False)]
        for r in rows:
            r[0] = str(r[0])  # source_id: JS numbers lose int64 precision
        (data / "src" / f"{k}.json").write_text(json.dumps(dict(cols=cols, rows=rows), separators=(",", ":")))
        first.append(str(int(part["source_id"].iloc[0])))

    tree = Path("paper/figs/classes_tree.svg")  # scripts/classes_tree.py, shown on the About page
    if tree.exists():
        shutil.copy(tree, data / "classes_tree.svg")

    D = Path("data/epoch_image")
    meta = dict(
        version=2, built=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC"), code_version=a.code_version,
        # make_release.py checks these against the catalogue it packs
        catalogue_md5=dict(fullrun=file_md5(a.catalogue), control=file_md5(a.control) if Path(a.control).exists() else None),
        n_targets=len(cat), n_ok=len(ok), n_targets_ok=len(tok), status=cat["status"].value_counts().to_dict(),
        classes=[dict(id=c, label=l, n=int((tok["cls"].map(codes) == codes[c]).sum())) for c, l in CLASSES],
        samples=[dict(id="targets", label="targets", n=int(((ok["sample"] & 1) == 1).sum()),
                      ndet=int(ok["detected"][(ok["sample"] & 1) == 1].sum())),
                 dict(id="control", label="control sample (1 %, no selection)", n=int(((ok["sample"] & 2) == 2).sum()),
                      ndet=int(ok["detected"][(ok["sample"] & 2) == 2].sum()))],
        models=MODELS, rules=DET | dict(red_bprp=RED_BPRP), det_summary=det_summary(tok),
        columns=[dict(name=n, label=l, unit=u, desc=d, nd=k) for n, l, u, d, k in COLUMNS],
        shards=first,
        completeness=dict(bright=completeness(D / "inject_grid_v7" / "eval.ecsv", "selections/inject_hosts.ecsv"),
                          faint=completeness(D / "faint_inject_v7" / "eval.ecsv", "selections/faint_hosts.ecsv"),
                          faint_nss=completeness(D / "inject_nss_faint" / "eval.ecsv", "selections/inject_nss_hosts.ecsv"),
                          faint_q=completeness(D / "inject_q_faint" / "eval.ecsv", "selections/inject_nss_hosts.ecsv"),
                          bright_q=completeness(D / "inject_q_bright" / "eval.ecsv", "selections/inject_q_bright_hosts.ecsv")),
    )
    (data / "meta.json").write_text(json.dumps(meta, indent=1))

    dl = site / "download"; dl.mkdir(exist_ok=True)
    fitted = cat[cat["status"] != "unfetched"]
    fitted.to_parquet(dl / "gaia_pairs.parquet", index=False)
    (dl / "gaia_pairs.sqlite").unlink(missing_ok=True)
    with sqlite3.connect(dl / "gaia_pairs.sqlite") as db:
        fitted.to_sql("pairs", db, index=False)
        db.execute("CREATE UNIQUE INDEX i_sid ON pairs(source_id)")
    fitted.to_csv(dl / "gaia_pairs.csv.gz", index=False, float_format="%.6g")
    if len(ctl):
        cf = ctl[ctl["status"] != "unfetched"]
        cf.to_parquet(dl / "gaia_pairs_control.parquet", index=False)
        cf.to_csv(dl / "gaia_pairs_control.csv.gz", index=False, float_format="%.6g")
    sizes = {p.name: p.stat().st_size for p in dl.iterdir()}
    meta["downloads"] = sizes
    (data / "meta.json").write_text(json.dumps(meta, indent=1))
    colsize = sum(p.stat().st_size for p in (data / "col").iterdir())
    srcsize = sum(p.stat().st_size for p in (data / "src").iterdir())
    print(f"{len(ok)} fitted (targets {len(tok)} of {len(cat)}, control-only {len(ok) - len(tok)}); columns {colsize / 1e6:.1f} MB ({colsize / len(ok) / len(COLUMNS):.1f} B/value), "
          f"shards {len(first)} x {srcsize / len(first) / 1e3:.0f} kB; downloads "
          + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in sizes.items()))


if __name__ == "__main__":
    main()
