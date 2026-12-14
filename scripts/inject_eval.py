"""Evaluate a blind injection grid (scripts/inject_grid.py): detection, model choice, accuracy vs truth.

    uv run scripts/inject_eval.py OUTDIR [--det 3.0] [--det-faint 5.0] [--thr 0.5]
        [--thr-table selections/det_threshold.ecsv --hosts HOSTS.ecsv [--unfloored]]
        [--qmap data/catalogue/qmap.npz --hosts HOSTS.ecsv [--qdet 0.03]]

Detection: dchi2/window > --det, or > --det-faint if the fitted f < 0.1 (as in the paper). With --thr-table, the
per-G thresholds of scripts/det_threshold.py (host G from --hosts); --unfloored uses the raw null quantile q_null.
With --qmap, detection is q < --qdet (catalogue rule, scripts/qvalue.py), q from the host G and the fitted rho, f.
"""
import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--det", type=float, default=3.0); ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--det-faint", type=float, default=5.0)
ap.add_argument("--thr-table"); ap.add_argument("--hosts"); ap.add_argument("--unfloored", action="store_true")
ap.add_argument("--qmap"); ap.add_argument("--qdet", type=float)
a = ap.parse_args()
host_g = {int(r["source_id"]): float(r["g"]) for r in Table.read(a.hosts)} if a.hosts else {}
out = Path(a.out)
truth = Table.read(out / "truth.ecsv")
rows = []
for t in truth:
    fl, fq = out / "lin" / f"{t['name']}_joint.ecsv", out / "quad" / f"{t['name']}_joint.ecsv"
    if not (fl.exists() and fq.exists()):
        continue
    rl, rq = Table.read(fl)[0], Table.read(fq)[0]
    gain = (rl["chi2"] - rq["chi2"]) / rl["n_win"]
    r = rq if gain > a.thr else rl
    det = (r["chi2_single"] - r["chi2"]) / r["n_win"]
    fit = np.array([r["dra*"], r["ddec"]]); tru = np.array([t["dra"], t["ddec"]])
    d_true, d_mirr = np.hypot(*(fit - tru)), np.hypot(*(fit + tru))
    rows.append(dict(name=t["name"], host=t["host"], rho_t=t["rho"], f_t=t["f"], model="quad" if gain > a.thr else "lin",
                     det=det, rho=r["rho"], f=r["f"], dpos=min(d_true, d_mirr), mirror=d_mirr < d_true,
                     drho=r["rho"] - t["rho"],
                     dpa=((np.degrees(np.arctan2(*fit)) - np.degrees(np.arctan2(*(tru if d_true <= d_mirr else -tru))) + 180) % 360 - 180) if t["rho"] > 0 else np.nan,
                     dmu=np.hypot(r["mu_ra*"] - t["mura"], r["mu_dec"] - t["mudec"]) if d_true <= d_mirr else np.hypot(r["mu_ra*"] + t["mura"], r["mu_dec"] + t["mudec"])))
s = Table(rows=rows)
if a.qmap:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import ingest
    import qvalue
    a.qdet = a.qdet or ingest.Q_DET
    s["q"] = qvalue.qvalues(qvalue.load(a.qmap), [host_g[int(h)] for h in s["host"]], s["rho"], s["f"], s["det"])
s.write(out / "eval.ecsv", overwrite=True)
nul = s[s["rho_t"] == 0]
print(f"{len(s)} fits ({len(nul)} nulls).  Nulls: det median {np.median(nul['det']):.2f} max {np.max(nul['det']):.2f}, "
      f"rho max {np.max(nul['rho']):.1f}, quad chosen {np.sum(nul['model'] == 'quad')}/{len(nul)}")
inj = s[s["rho_t"] > 0]


def threshold(t):
    f = np.asarray(t["f"], float)
    thr = np.where(f < 0.1, a.det_faint, a.det)
    if a.thr_table:
        g = np.array([host_g[int(h)] for h in t["host"]])
        for r in Table.read(a.thr_table):
            m = (g >= r["g0"]) & (g < r["g1"]) & ((f < 0.1) == (r["regime"] == "faint_companion"))
            thr[m] = r["q_null"] if a.unfloored else r["thr"]
    return thr


def detected(t):
    if a.qmap:
        return np.asarray(t["q"]) < a.qdet
    return t["det"] > threshold(t)


print(f"nulls above threshold: {np.sum(detected(nul))}/{len(nul)}")

print(f"\ndetection fraction ({f'q < {a.qdet}' if a.qmap else 'table ' + a.thr_table + (' unfloored' if a.unfloored else '') if a.thr_table else f'det > {a.det}, > {a.det_faint} if f < 0.1'}) and accuracy of detected ones, by injected rho and f:")
print(" rho   f    N  det_frac  med|drho|  med|dPA|  mirror  med df   med dmu")
for rho in sorted(set(np.round(inj["rho_t"]))):
    for f in sorted(set(inj["f_t"])):
        m = (np.round(inj["rho_t"]) == rho) & (inj["f_t"] == f)
        if not m.any():
            continue
        d = m & detected(inj)
        fr = d.sum() / m.sum()
        print(f"{rho:4.0f} {f:4.2f} {m.sum():3d}  {fr:6.2f}   " + (
            f"{np.median(np.abs(inj['drho'][d])):7.1f}  {np.median(np.abs(inj['dpa'][d])):7.1f}  {np.mean(inj['mirror'][d]):5.2f}  "
            f"{np.median(inj['f'][d] - inj['f_t'][d]):+6.2f}  {np.median(inj['dmu'][d]):6.1f}" if d.any() else "   (none)"))
d = detected(inj)
print(f"\noverall: detected {d.sum()}/{len(inj)}; of detected: median |drho| {np.median(np.abs(inj['drho'][d])):.1f} mas, "
      f"rms drho/rho {np.std(inj['drho'][d] / inj['rho_t'][d]):.3f}, median |dPA| {np.median(np.abs(inj['dpa'][d])):.1f} deg, "
      f"mirror {np.mean(inj['mirror'][d]):.2f}, quad chosen {np.mean(inj['model'][d] == 'quad'):.2f}")
