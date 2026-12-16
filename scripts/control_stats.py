"""The 1 % random control sample (G < 13, no other cut): what the target selection misses, twins against RUWE,
and whether the detection thresholds carry over to an unselected sample.

    uv run scripts/control_stats.py prepare            # network (via fetch_inputs.py): data/targets/control_list.ecsv
    uv run scripts/control_stats.py analyse CAT.parquet [OUT.md]   # local; CAT from ingest.py ... --xmatch data/xmatch_control

RUWE, IPD multi-peak and harmonic amplitude come from all_source_astrometry, as for the targets (target_list.py).
'passes' = would pass the target selection (RUWE > 1.4, multi-peak <= 2, A_h above the single-star p90).
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table, vstack

CONTROL = Path("data/targets/control_1pc.ecsv")
LIST = Path("data/targets/control_list.ecsv")
COLS = ("a.source_id, a.raw_g_mean_mag AS g, a.ecl_lat, a.ruwe, a.ipd_frac_multi_peak AS mp, "
        "a.ipd_gof_harmonic_amplitude AS hamp, a.in_gaia_source")
RUWE_BINS = [0, 1.1, 1.2, 1.4, 2, 4, 1e9]
CHUNK = 40_000


def prepare():
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    c = Table.read(CONTROL)
    parts = []
    for i in range(0, len(c), CHUNK):
        f = Path(tempfile.mkdtemp()) / "ids.xml"
        Table({"source_id": c["source_id"][i:i + CHUNK]}).write(f, format="votable")
        for attempt in range(5):
            try:
                parts.append(Gaia.launch_job_async(
                    f"SELECT {COLS} FROM tap_upload.ids AS u JOIN gaiadr4.all_source_astrometry AS a ON a.source_id = u.source_id",
                    upload_resource=str(f), upload_table_name="ids", verbose=False).get_results())
                break
            except Exception as e:  # noqa: BLE001 — ESA returns intermittent HTTP 500
                print(f"chunk {i}: retry after {e!r}", flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError(f"chunk {i} failed")
        print(f"chunk {i}: {len(parts[-1])}", flush=True)
    t = vstack(parts)
    t.rename_columns(t.colnames, [x.lower() for x in t.colnames])
    ref = Table.read("selections/hamp_ref.ecsv")
    beta, g = np.abs(np.asarray(t["ecl_lat"], float)), np.asarray(t["g"], float)
    p90 = np.full(len(t), np.nan)
    for r in ref:
        m = (beta >= r["beta0"]) & (beta < r["beta1"]) & (g >= r["g0"]) & (g < r["g1"])
        p90[m] = r["p90"]
    t["hamp_p90"] = p90
    tiles = {int(s): str(x) for s, x in zip(c["source_id"], c["tile"])}
    t["tile"] = [tiles[int(s)] for s in t["source_id"]]
    t.sort(["tile", "source_id"])
    t.write(LIST, overwrite=True)
    print(f"{len(t)} of {len(c)} control sources -> {LIST}")


def pct(x):
    return f"{100 * x:.1f}"


def analyse(cat_path, out=None):
    d = pd.read_parquet(cat_path)
    d = d[d["status"] == "ok"].copy()
    for c in ("ruwe", "mp", "hamp", "hamp_p90", "rho", "f", "g"):
        d[c] = d[c].astype(float)
    d["passes"] = (d["ruwe"] > 1.4) & (d["mp"] <= 2) & (d["hamp"] > d["hamp_p90"])
    d["ruwe_bin"] = pd.cut(d["ruwe"], RUWE_BINS, right=False)
    det = d["detected"].astype(bool)
    lines = [f"# Control sample: {len(d)} fitted sources ({cat_path})", ""]

    main = d[d.cls == "pair"]
    for lo, hi in ((40, 200), (200, 250), (40, 250)):
        x = main[(main["rho"] >= lo) & (main["rho"] <= hi)]
        lines += [f"{lo}–{hi} mas: {len(x)} pairs, {x.passes.sum()} pass selection ({pct(x.passes.mean())} %), multi-peak fails {pct((x['mp'] > 2).mean())} %.", ""]
    lines += ["## Detection rate against RUWE", "", "| RUWE | N | detected % | of which pass selection % | twins (f > 0.6) among detections % | suspect % |",
              "|---|---|---|---|---|---|"]
    for b, x in d.groupby("ruwe_bin", observed=True):
        dx = x["detected"].astype(bool)
        lines.append(f"| {b} | {len(x)} | {pct(dx.mean())} | {pct(x['passes'][dx].mean()) if dx.any() else '-'} | "
                     f"{pct((x['f'][dx] > 0.6).mean()) if dx.any() else '-'} | {pct((x['cls'] == 'suspect').mean())} |")

    lines += ["", "## Completeness of the target selection (detections only)", ""]
    for name, m in (("all detections", det), ("rho 60-200 mas", det & d["rho"].between(60, 200)),
                    ("rho 60-200 mas, f >= 0.3", det & d["rho"].between(60, 200) & (d["f"] >= 0.3))):
        x = d[m]
        if not len(x):
            continue
        fail_ruwe, fail_mp = x["ruwe"] <= 1.4, x["mp"] > 2
        fail_hamp = ~(x["hamp"] > x["hamp_p90"])
        lines.append(f"- {name}: {len(x)}, pass the selection {pct(x['passes'].mean())} %; fail RUWE {pct(fail_ruwe.mean())} %, "
                     f"multi-peak {pct(fail_mp.mean())} %, A_h {pct(fail_hamp.mean())} % (not exclusive)")
    lines += ["", "Scaled to all G < 13 stars: x100 (1 % random sample)."]

    lines += ["", "## Twins against RUWE (detections with rho >= 60 mas)", "", "| RUWE | detections | f > 0.6 % | f > 0.9 % |", "|---|---|---|---|"]
    w = d[det & (d["rho"] >= 60)]
    for b, x in w.groupby("ruwe_bin", observed=True):
        lines.append(f"| {b} | {len(x)} | {pct((x['f'] > 0.6).mean())} | {pct((x['f'] > 0.9).mean())} |")

    lines += ["", "## Thresholds on an unselected sample", ""]
    if "nss_type" in d:
        n = d[d["nss_type"].isin(["Orbital", "AstroSpectroSB1"]) & (d["nss_rmax"].astype(float) < 10)]
        lines.append(f"- in-sample NSS nulls (astrometric orbit, a(1+e) < 10 mas): {len(n)}, detected {pct(n['detected'].astype(bool).mean())} % "
                     f"(targets: ~0.5 % by construction)")
    s = d[d["ruwe"] < 1.2]
    lines.append(f"- RUWE < 1.2: {len(s)}, detected {pct(s['detected'].astype(bool).mean())} %, of which rho < 60 mas "
                 f"{pct((s['rho'][s['detected'].astype(bool)] < 60).mean()) if s['detected'].any() else '-'} %")
    w = d["warn"].fillna("")
    r = d[w.str.contains("red|lpv") | d["flag"].fillna("").str.contains("red|lpv")]
    lines.append(f"- red / LPV: {len(r)}, suspect {pct((r['cls'] == 'suspect').mean())} %, detected {pct(r['detected'].astype(bool).mean())} %")
    txt = "\n".join(lines)
    print(txt)
    if out:
        Path(out).write_text(txt + "\n")


if __name__ == "__main__":
    {"prepare": prepare, "analyse": lambda: analyse(*sys.argv[2:4])}[sys.argv[1]]()
