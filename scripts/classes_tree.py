"""Decision tree of the catalogue classes, flags and warnings (rules of scripts/ingest.py), with counts.

    uv run scripts/classes_tree.py data/catalogue/fullrun.parquet paper/figs/classes_tree   (writes .pdf and .png)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon

sys.path.insert(0, __import__("os").path.dirname(__file__))
from ingest import FAINT_CLOSE, FAINT_WIDE, FAINT_WIDE_F, F_FAINT, MU_MAX, NEAR_FLOOR_RHO, RED_BPRP, RHO_MAX, THR_QUAD  # noqa: E402

d = pd.read_parquet(sys.argv[1])
ok = d[d["status"] == "ok"]
flag = ok["flag"].fillna("")
runaway = flag.str.contains("no_single|rho>|mu_rel")
redlpv = flag.str.contains("red|lpv") & ~runaway
clean = ok[flag == ""]
det = clean[clean["detected"]]
n = dict(all=len(d), unfit=int((d["status"] != "ok").sum()), ok=len(ok), quad=int((ok["model"] == "quad").sum()),
         runaway=int(runaway.sum()), redlpv=int(redlpv.sum()), null=int((~clean["detected"]).sum()),
         det=len(det), nf=int((det["rho"] < NEAR_FLOOR_RHO).sum()), pair=int((det["rho"] >= NEAR_FLOOR_RHO).sum()),
         fc=int(det["warn"].str.contains("faint_close").sum()), fw=int(det["warn"].str.contains("faint_wide").sum()))
fmt = lambda k: f"{n[k]:,}".replace(",", " ")

INK, CLS, DEC, WARN = "#222", "#dbe9f7", "#f4f4f4", "#fbe3c6"
fig, ax = plt.subplots(figsize=(7.2, 7.6))
ax.set_xlim(0, 100); ax.set_ylim(6, 116); ax.axis("off")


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
box(X, 111, 62, 7, "target: $G < 13$, RUWE $> 1.4$, multi-peak $\\leq 2$ %, $A_h$ above the single-star p90\n"
    f"{fmt('all')} sources", fc="white")
arrow(X, 107.3, X, 102.6)
diamond(X, 99, 30, 7, "epoch images\nfetched and fitted?")
arrow(X + 15, 99, 80, 99, "no", dy=1.3)
box(88, 99, 18, 6, f"unfitted / failed\n{fmt('unfit')}", fc="white", size=7)
arrow(X, 95.5, X, 90.6, "yes")
box(X, 87, 46, 7, f"fit with linear motion and with acceleration ({fmt('ok')})\n"
    f"acceleration kept if $\\chi^2$ drops by $> {THR_QUAD}$ per window ({fmt('quad')})", fc="white", size=7)
arrow(X, 83.3, X, 78.6)
diamond(X, 74.5, 38, 8, f"runaway fit? single-star $\\chi^2$ missing,\n$\\rho > {RHO_MAX:.0f}$ mas or $|\\mu_{{rel}}| > {MU_MAX:.0f}$ mas/yr", size=6.8)
arrow(X + 19, 74.5, 80, 74.5, "yes", dy=1.3)
arrow(X, 70.5, X, 65.6, "no")
diamond(X, 61.5, 38, 8, f"$G_{{BP}}-G_{{RP}} > {RED_BPRP:.0f}$ or a\nDR4 long-period variable?", size=6.8)
arrow(X + 19, 61.5, 80, 61.5, "yes", dy=1.3)
box(88, 68, 18, 15, f"flag: runaway\n{fmt('runaway')}\n\nflag: red / lpv\n{fmt('redlpv')}", size=7)
ax.text(88, 77.2, "suspect", ha="center", fontsize=7.5, weight="bold")
arrow(X, 57.5, X, 52.6, "no")
diamond(X, 48.5, 38, 8, "$\\Delta\\chi^2/N_{win}$ above the threshold\nfor its $G$ and fitted $f$?", size=6.8)
ax.plot([X - 19, 9], [48.5, 48.5], color=INK, lw=0.8)
ax.text(X - 21, 49.8, "no", fontsize=6.8, ha="right", style="italic")
arrow(9, 48.5, 9, 45.4)
box(9, 42, 14, 6, f"no pair\n{fmt('null')}", size=7.5, bold=True)
arrow(X, 44.5, X, 39.6, f"yes ({fmt('det')})")
diamond(X, 35.5, 26, 7, f"$\\rho < {NEAR_FLOOR_RHO:.0f}$ mas?")
ax.plot([X - 13, 9], [35.5, 35.5], color=INK, lw=0.8)
ax.text(X - 15, 36.8, "yes", fontsize=6.8, ha="right", style="italic")
arrow(9, 35.5, 9, 32.4)
box(9, 29, 14, 6, f"near floor\n{fmt('nf')}", bold=True)
arrow(X, 32, X, 26.1, "no")
box(X, 22.5, 22, 6.5, f"pair\n{fmt('pair')}", bold=True, size=8.5)
# warnings
ax.plot([X + 11, 62], [22.5, 22.5], color=INK, lw=0.8, ls=":")
ax.plot([9, 9, 77, 77], [25.6, 12.5, 12.5, 14.6], color=INK, lw=0.8, ls=":")
box(77, 22.5, 30, 15, f"warnings (class unchanged),\nfitted $f < {F_FAINT}$ only:\n\n"
    f"faint_close: $\\rho < {FAINT_CLOSE:.0f}$ mas\n{fmt('fc')}\n\n"
    f"faint_wide: $f < {FAINT_WIDE_F}$, $\\rho > {FAINT_WIDE:.0f}$ mas\n{fmt('fw')}", fc=WARN, size=6.8)
ax.text(2, 8.5, "Classes: blue boxes. Counts from the catalogue of " + str(pd.Timestamp.now().date()) +
        "; suspect fits do not count as detections.", fontsize=6.3, color="#555")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{sys.argv[2]}.{ext}", dpi=170)
print(n)
