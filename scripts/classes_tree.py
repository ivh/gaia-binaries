"""Decision tree of the catalogue classes, flags and warnings (rules of scripts/ingest.py), with counts.

    uv run scripts/classes_tree.py data/catalogue_v2/fullrun.parquet paper/figs/classes_tree   (writes .pdf for the paper and .svg for the site)
    uv run scripts/classes_tree.py - paper/figs/classes_tree   (the rules without counts, .pdf only: for the paper while the fits are running)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon

sys.path.insert(0, __import__("os").path.dirname(__file__))
from qvalue import BAD_MAX, BAD_NEIGHBOUR, G_MIN, MIN_CLEAN  # noqa: E402
from ingest import FAINT_CLOSE, FAINT_WIDE, FAINT_WIDE_F, F_FAINT, MU_MAX, NEAR_FLOOR_RHO, NEAR_NEIGHBOUR, PAIR_MAX, POOR_FIT, Q_DET, RED_BPRP, RED_RHO, RHO_MAX, THR_QUAD  # noqa: E402

counts = sys.argv[1] != "-"
if counts:
    d = pd.read_parquet(sys.argv[1])
    ok = d[d["status"] == "ok"]
    flag = ok["flag"].fillna("")
    badwin = flag.str.contains("bad_windows|too_bright")
    nosingle = flag.str.contains("no_single") & ~badwin
    runaway = flag.str.contains("rho>|mu_rel") & ~nosingle & ~badwin
    red = flag.str.contains("red") & ~nosingle & ~runaway & ~badwin
    clean = ok[flag == ""]
    det = clean[clean["detected"]]
    n = dict(bad=int(badwin.sum()), all=len(d), unfit=int((d["status"] != "ok").sum()), ok=len(ok), quad=int((ok["model"] == "quad").sum()),
             nosingle=int(nosingle.sum()), runaway=int(runaway.sum()), red=int(red.sum()),
             null=int((ok["cls"] == "null").sum()), above=int((ok["cls"] != "null").sum() - nosingle.sum() - badwin.sum()),
             det=len(det), outside=int((ok.cls == "outside_range").sum()), nf=int((det["rho"] < NEAR_FLOOR_RHO).sum()), pair=int((det.cls == "pair").sum()),
             fc=int(det["warn"].str.contains("faint_close").sum()), fw=int(det["warn"].str.contains("faint_wide").sum()),
             nn=int(det["warn"].str.contains("near_neighbour").sum()), sec=int(det["warn"].str.contains("dr4_secondary").sum()), poor=int(det["warn"].str.contains("poor_fit").sum()),
             weak=int(det["warn"].str.contains("weak").sum()),
             rl=int(det["warn"].str.contains("red|lpv").sum()))
fmt = lambda *k: f"{sum(n[x] for x in k):,}".replace(",", " ") if counts else "[todo]"

INK, CLS, DEC, WARN = "#222", "#dbe9f7", "#f4f4f4", "#fbe3c6"
fig, ax = plt.subplots(figsize=(7.2, 8.8))
ax.set_xlim(0, 100); ax.set_ylim(2, 128); ax.axis("off")


def box(x, y, w, h, s, fc=CLS, size=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=INK, lw=0.8))
    ax.text(x, y, s, ha="center", va="center", fontsize=size, weight="bold" if bold else "normal")


def diamond(x, y, w, h, s, size=7.2):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], fc=DEC, ec=INK, lw=0.8))
    ax.text(x, y, s, ha="center", va="center", fontsize=size)


def arrow(x1, y1, x2, y2, s=None, side="right", dy=0):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    if s:
        ax.text((x1 + x2) / 2 + (1.2 if side == "right" else -1.2), (y1 + y2) / 2 + dy, s, fontsize=6.8,
                ha="left" if side == "right" else "right", va="center", style="italic")


X = 38  # main column
box(X, 123, 62, 7, "target: $G < 13$, RUWE $> 1.4$, multi-peak $\\leq 2$ %, $A_h$ above the single-star p90\n"
    f"{fmt('all') if counts else '353\u2009837'} sources", fc="white")
arrow(X, 119.3, X, 115.6)
diamond(X, 112, 30, 7, "epoch images\nfetched and fitted?")
arrow(X + 15, 112, 80, 112, "no", dy=1.3)
box(88, 112, 18, 6, f"unfitted / failed\n{fmt('unfit')}", fc="white", size=7)
arrow(X, 108.5, X, 104.6, "yes")
box(X, 101, 46, 7, f"fit with linear motion and with acceleration ({fmt('ok')})\n"
    f"acceleration kept if $\\chi^2$ drops by $> {THR_QUAD}$ per window ({fmt('quad')})", fc="white", size=7)
arrow(X, 97.3, X, 93.6)
diamond(X, 89.5, 50, 8.4, f"$G < {G_MIN:g}$, or $>${100 * BAD_MAX:.0f} % bad windows and\n($<${MIN_CLEAN} good ones or neighbour $<${BAD_NEIGHBOUR / 1000:g}\")?", size=6.8)
arrow(X + 25, 89.5, 80, 89.5, "yes", dy=1.3)
arrow(X, 85.5, X, 81.1, "no")
diamond(X, 77.5, 30, 7, "single-star $\\chi^2$\nmissing?", size=6.8)
arrow(X + 15, 77.5, 80, 77.5, "yes", dy=1.3)
arrow(X, 74, X, 69.6, "no")
diamond(X, 65.5, 38, 8, f"q-value $< {Q_DET}$ for its $G$, fitted\n$\\rho$, $f$ and $\\Delta\\chi^2/N_{{win}}$?", size=6.8)
ax.plot([X - 19, 9], [65.5, 65.5], color=INK, lw=0.8)
ax.text(X - 21, 66.8, "no", fontsize=6.8, ha="right", style="italic")
arrow(9, 65.5, 9, 61.9)
box(9, 58.5, 14, 6, f"no pair\n{fmt('null')}", size=7.5, bold=True)
arrow(X, 61.5, X, 57.1, f"yes ({fmt('above')})")
diamond(X, 53, 38, 8, f"runaway: $\\rho > {RHO_MAX:.0f}$ mas or\n$|\\mu_{{rel}}| > {MU_MAX:.0f}$ mas/yr?", size=6.8)
arrow(X + 19, 53, 80, 53, "yes", dy=1.3)
arrow(X, 49, X, 44.6, "no")
diamond(X, 40.5, 40, 8.5, f"$G_{{BP}}-G_{{RP}} > {RED_BPRP:g}$,\nwith $\\rho < {RED_RHO:.0f}$ mas?", size=6.6)
arrow(X + 20, 40.5, 80, 40.5, "yes", dy=1.3)
box(88, 65, 18, 53, f"bad windows,\n$G < {G_MIN:g}$\n{fmt('bad')}\n\n\n\nno single $\\chi^2$\n{fmt('nosingle')}\n\n\n\n\nrunaway\n{fmt('runaway')}\n\n\n\n\nvery red\n{fmt('red')}", size=7)
ax.text(88, 93.3, "suspect", ha="center", fontsize=7.5, weight="bold")
arrow(X, 36.25, X, 32.1, f"no ({fmt('det', 'outside')})")
diamond(X, 28.5, 26, 7, "separation")
arrow(X + 13, 28.5, 66, 28.5)
ax.text(X + 14, 29.8, f">{PAIR_MAX:.0f} mas", fontsize=6.8, style="italic", va="center")
box(79, 29, 25, 6, f"outside range\n{fmt('outside')}", bold=True)
ax.plot([X - 13, 9], [28.5, 28.5], color=INK, lw=0.8)
ax.text(X - 15, 29.8, "<40 mas", fontsize=6.8, ha="right", style="italic")
arrow(9, 28.5, 9, 25.4)
box(9, 22, 14, 6, f"near floor\n{fmt('nf')}", bold=True)
arrow(X, 25, X, 20.6, f"40–{PAIR_MAX:.0f} mas")
box(X, 17, 22, 6.5, f"pair\n{fmt('pair')}", bold=True, size=8.5)
ax.plot([X + 11, 62], [17, 17], color=INK, lw=0.8, ls=":")
ax.plot([9, 9, 77, 77], [18.6, 6.2, 6.2, 7.3], color=INK, lw=0.8, ls=":")
box(77, 16.2, 32, 17, f"warnings (class unchanged)\nDR4 secondary  {fmt('sec')}\n"
    f"near_neighbour: $< {NEAR_NEIGHBOUR / 1000:.1f}''$  {fmt('nn')}\n"
    f"poor_fit: reduced $\\chi^2 > {POOR_FIT:.0f}$  {fmt('poor')}\n"
    f"weak: not with the small orbits alone  {fmt('weak')}\n"
    f"red / lpv (other detections)  {fmt('rl')}\n"
    f"faint_close: $f < {F_FAINT}$, $\\rho < {FAINT_CLOSE:.0f}$ mas  {fmt('fc')}\n"
    f"faint_wide: $f < {FAINT_WIDE_F}$, $\\rho > {FAINT_WIDE:.0f}$ mas  {fmt('fw')}", fc=WARN, size=6.6)
ax.text(2, 4.5, "Classes: blue boxes. " + (f"Counts from the catalogue of {pd.Timestamp.now().date()}. " if counts else "") +
        "Only pair and near floor count as detections.", fontsize=6.3, color="#555")
fig.tight_layout()
for ext in ("pdf", "svg") if counts else ("pdf",):
    fig.savefig(f"{sys.argv[2]}.{ext}", dpi=170)
if counts:
    print(n)
