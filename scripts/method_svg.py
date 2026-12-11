"""Schematic of the epoch-image pair fit (scan -> window profile -> many scans -> joint fit -> track).

    uv run scripts/method_svg.py paper/figs/method.svg
"""
import sys

import numpy as np

W, H = 1240, 380
INK, COMP, MODEL, MUTED, BAR = "#222", "#e76624", "#257de0", "#999", "#c9c9c9"
DRA, DDE = 75.0, 80.0          # companion at tref [mas]
MU = (-9.0, 6.0)               # relative motion [mas/yr]
F_RATIO, SIG = 0.45, 40.0       # flux ratio, LSF sigma [mas]
SAMP = 58.9
out = []


def el(tag, **kw):
    a = " ".join(f'{k.rstrip("_").replace("_", "-")}="{v}"' for k, v in kw.items())
    out.append(f"<{tag} {a}/>")


def text(x, y, s, size=15, fill=INK, anchor="middle", style=""):
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
               f'font-family="Helvetica, Arial, sans-serif" {style}>{s}</text>')


def arrow(x1, y1, x2, y2, col=INK, w=1.6, head=8, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}"{d}/>')
    a = np.arctan2(y2 - y1, x2 - x1)
    p = [(x2, y2), (x2 - head * np.cos(a - 0.4), y2 - head * np.sin(a - 0.4)),
         (x2 - head * np.cos(a + 0.4), y2 - head * np.sin(a + 0.4))]
    out.append(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in p)}" fill="{col}"/>')


def lsf(x):
    return np.exp(-0.5 * (x / SIG) ** 2) + 0.06 * np.exp(-0.5 * (x / (3 * SIG)) ** 2)


def wproj(th, dra=DRA, dde=DDE):
    return dra * np.sin(th) + dde * np.cos(th)


def path(xs, ys):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def profile(x0, y0, wsep, width, height, nsamp=10, data=True, model=True, parts=False, comp=False, rng=None):
    """Window profile: sample bars (data) + model curve; x along scan, primary at the window centre."""
    sc = width / (nsamp * SAMP)
    edges = (np.arange(nsamp + 1) - nsamp / 2) * SAMP
    fine = np.linspace(edges[0], edges[-1], 400)
    tot = lambda x: (lsf(x) + F_RATIO * lsf(x - wsep)) / (1 + F_RATIO)
    peak = tot(fine).max()
    hy = height / peak
    if data:
        for a, b in zip(edges[:-1], edges[1:]):
            xs = np.linspace(a, b, 30); v = tot(xs).mean()
            if rng is not None:
                v *= 1 + 0.03 * rng.standard_normal()
            el("rect", x=f"{x0 + a * sc + 0.8:.1f}", y=f"{y0 - v * hy:.1f}", width=f"{(b - a) * sc - 1.6:.1f}",
               height=f"{v * hy:.1f}", fill=BAR)
    if parts:
        out.append(f'<path d="{path(x0 + fine * sc, y0 - lsf(fine) / (1 + F_RATIO) * hy)}" fill="none" stroke="{INK}" stroke-width="1.4"/>')
        out.append(f'<path d="{path(x0 + fine * sc, y0 - F_RATIO * lsf(fine - wsep) / (1 + F_RATIO) * hy)}" fill="none" stroke="{COMP}" stroke-width="1.6"/>')
    if comp:
        out.append(f'<path d="{path(x0 + fine * sc, y0 - F_RATIO * lsf(fine - wsep) / (1 + F_RATIO) * hy)}" fill="none" stroke="{COMP}" stroke-width="1.4"/>')
    if model:
        out.append(f'<path d="{path(x0 + fine * sc, y0 - tot(fine) * hy)}" fill="none" stroke="{MODEL}" stroke-width="1.8"/>')
    el("line", x1=f"{x0 + edges[0] * sc:.1f}", y1=f"{y0:.1f}", x2=f"{x0 + edges[-1] * sc:.1f}", y2=f"{y0:.1f}", stroke=MUTED, stroke_width="1")
    return sc


def scan_icon(cx, cy, th, r=13):
    """Little arrow showing the scan direction on the sky (E left, N up)."""
    dx, dy = -np.sin(th), -np.cos(th)
    out.append(f'<circle cx="{cx}" cy="{cy}" r="{r + 4}" fill="none" stroke="#e5e5e5"/>')
    arrow(cx - r * dx, cy - r * dy, cx + r * dx, cy + r * dy, col=INK, w=1.4, head=6)
    out.append(f'<circle cx="{cx}" cy="{cy}" r="2.2" fill="{INK}"/>')


def panel_label(x, s):
    out.append(f'<circle cx="{x}" cy="26" r="11" fill="{INK}"/>')
    text(x, 31, s, 13, "#fff", style='font-weight="bold"')


rng = np.random.default_rng(3)

# ---------- 1: scan over the pair on the sky ----------
cx, cy, s1 = 128, 205, 0.75
panel_label(22, "1")
th0 = np.radians(62)
ux, uy = -np.sin(th0), -np.cos(th0)             # scan direction on screen (E left)
for th in np.radians([10, 105, 150]):
    vx, vy = -np.sin(th), -np.cos(th)
    arrow(cx - 105 * vx, cy - 105 * vy, cx + 105 * vx, cy + 105 * vy, col="#ddd", w=1.2, head=7)
# window strip along the scan
L, Wd = 190, 26
corners = [(cx + a * L / 2 * ux + b * Wd / 2 * uy, cy + a * L / 2 * uy - b * Wd / 2 * ux) for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
out.append(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in corners)}" fill="#f2f2f2" stroke="{MUTED}"/>')
for k in range(1, 8):
    a = -L / 2 + k * L / 8
    out.append(f'<line x1="{cx + a * ux + Wd / 2 * uy:.1f}" y1="{cy + a * uy - Wd / 2 * ux:.1f}" x2="{cx + a * ux - Wd / 2 * uy:.1f}" '
               f'y2="{cy + a * uy + Wd / 2 * ux:.1f}" stroke="#ddd"/>')
arrow(cx - 112 * ux, cy - 112 * uy, cx + 112 * ux, cy + 112 * uy, col=INK, w=1.6, head=9)
px, py = cx - DRA * s1, cy - DDE * s1            # companion (E left)
w0 = wproj(th0)
fx, fy = cx + w0 * s1 * ux, cy + w0 * s1 * uy    # foot of the projection on the scan axis
out.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{fx:.1f}" y2="{fy:.1f}" stroke="{COMP}" stroke-dasharray="3 3"/>')
out.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{fx:.1f}" y2="{fy:.1f}" stroke="{COMP}" stroke-width="4" opacity="0.8"/>')
out.append(f'<circle cx="{cx}" cy="{cy}" r="8" fill="{INK}"/><circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{COMP}"/>')
text((cx + fx) / 2 + 12, (cy + fy) / 2 + 16, "w", 16, COMP, style='font-style="italic"')
# theta arc from north
r = 34; a0 = 0; a1 = th0
pts = [(cx - r * np.sin(t), cy - r * np.cos(t)) for t in np.linspace(a0, a1, 20)]
out.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy - 70}" stroke="{MUTED}" stroke-dasharray="2 3"/>')
out.append(f'<path d="{path(*zip(*pts))}" fill="none" stroke="{MUTED}"/>')
text(cx - 24, cy - 40, "θ", 15, INK, style='font-style="italic"')
text(cx, 70, "N", 12, MUTED); text(20, cy + 4, "E", 12, MUTED)

# ---------- 2: one window profile ----------
x2, y2 = 370, 230
panel_label(275, "2")
sc = profile(x2, y2, w0, 180, 120, data=True, model=False, parts=True)
xc = x2; xw = x2 + w0 * sc
out.append(f'<line x1="{xc}" y1="{y2 + 6}" x2="{xc}" y2="{y2 + 18}" stroke="{INK}"/>')
out.append(f'<line x1="{xw:.1f}" y1="{y2 + 6}" x2="{xw:.1f}" y2="{y2 + 18}" stroke="{COMP}"/>')
arrow(xc, y2 + 12, xw, y2 + 12, col=COMP, w=1.4, head=6)
text(xc - 2, y2 + 34, "x₀", 14, INK, style='font-style="italic"')
text((xc + xw) / 2, y2 + 34, "w", 14, COMP, style='font-style="italic"')
text(xw + 30, y2 - 28, "f", 15, COMP, style='font-style="italic"')
text(x2 - 70, y2 - 112, "F", 15, INK, style='font-style="italic"')
arrow(x2 - 95, y2 + 52, x2 + 95, y2 + 52, col=MUTED, w=1.2, head=6)

# ---------- 3: many scans (angle, time) ----------
x3 = 650
panel_label(520, "3")
thetas = np.radians([15, 62, 110, 160, 220, 290])
years = [2015.2, 2016.1, 2016.9, 2017.8, 2018.6, 2019.5]
rows_y = np.linspace(82, 345, len(thetas))
for th, yr, yy in zip(thetas, years, rows_y):
    tau = yr - 2017.5
    w = wproj(th, DRA + MU[0] * tau, DDE + MU[1] * tau)
    scan_icon(545, yy - 14, th)
    profile(x3, yy, w, 150, 34, comp=True, rng=rng)
    out.append(f'<circle cx="{x3 + w * 150 / (10 * SAMP):.1f}" cy="{yy + 5}" r="2.5" fill="{COMP}"/>')
out.append(f'<line x1="{x3}" y1="62" x2="{x3}" y2="352" stroke="{MUTED}" stroke-dasharray="2 3"/>')
arrow(735, 70, 735, 350, col=MUTED, w=1.2, head=7)
text(748, 214, "t", 15, MUTED, style='font-style="italic"')

# ---------- 4: one geometric model for all windows ----------
x4, y4 = 790, 200
panel_label(780, "4")
bx, by, bw, bh = 800, 120, 200, 62
out.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="#eef4fc" stroke="{MODEL}"/>')
text(bx + bw / 2, by + 26, "Δα*, Δδ, μ, (a), f", 15, INK)
text(bx + bw / 2, by + 48, "w = Δα* sin θ + Δδ cos θ", 13, INK, style='font-style="italic"')
arrow(bx, by + bh / 2, 736 + 16, by + bh / 2, col=MODEL, w=1.8, head=9)
# chi2 bars: single star vs pair
gx, gy = 830, 330
for k, (val, lab, col) in enumerate([(1.0, "single", MUTED), (0.42, "pair", MODEL)]):
    hh = 95 * val
    el("rect", x=f"{gx + k * 70}", y=f"{gy - hh:.1f}", width="44", height=f"{hh:.1f}", fill=col)
out.append(f'<circle cx="{gx + 22}" cy="{gy + 14}" r="5" fill="{INK}"/>')
out.append(f'<circle cx="{gx + 86}" cy="{gy + 14}" r="5" fill="{INK}"/><circle cx="{gx + 100}" cy="{gy + 14}" r="3.5" fill="{COMP}"/>')
text(gx - 12, gy - 40, "χ²", 16, INK, anchor="end", style='font-style="italic"')
arrow(bx + bw / 2, by + bh + 4, bx + bw / 2, 222, col=MODEL, w=1.4, head=7, dash="4 3")
text(bx + bw / 2 + 8, 216, "min Σ", 13, MODEL, anchor="start")

# ---------- 5: result: relative track ----------
cx5, cy5, s5 = 1140, 210, 0.8
panel_label(1035, "5")
out.append(f'<line x1="{cx5}" y1="{cy5 - 110}" x2="{cx5}" y2="{cy5 + 110}" stroke="#eee"/>'
           f'<line x1="{cx5 - 95}" y1="{cy5}" x2="{cx5 + 95}" y2="{cy5}" stroke="#eee"/>')
tt = np.linspace(-2.9, 2.5, 40)
tx = cx5 - (DRA + MU[0] * tt) * s5; ty = cy5 - (DDE + MU[1] * tt) * s5
out.append(f'<path d="{path(tx, ty)}" fill="none" stroke="{COMP}" stroke-width="2.2"/>')
arrow(tx[-3], ty[-3], tx[-1], ty[-1], col=COMP, w=2.2, head=9)
ccx, ccy = cx5 - DRA * s5, cy5 - DDE * s5
out.append(f'<ellipse cx="{ccx:.1f}" cy="{ccy:.1f}" rx="7" ry="6" fill="{COMP}" fill-opacity="0.2" stroke="{COMP}"/>')
out.append(f'<circle cx="{ccx:.1f}" cy="{ccy:.1f}" r="4.5" fill="{COMP}"/><circle cx="{cx5}" cy="{cy5}" r="8" fill="{INK}"/>')
out.append(f'<line x1="{cx5}" y1="{cy5}" x2="{ccx:.1f}" y2="{ccy:.1f}" stroke="{INK}" stroke-dasharray="3 3"/>')
text((cx5 + ccx) / 2 + 4, (cy5 + ccy) / 2 + 16, "ρ", 15, INK, style='font-style="italic"')
pa = np.arctan2(DRA, DDE); r = 26
pts = [(cx5 - r * np.sin(t), cy5 - r * np.cos(t)) for t in np.linspace(0, pa, 20)]
out.append(f'<path d="{path(*zip(*pts))}" fill="none" stroke="{MUTED}"/>')
text(cx5 + 4, cy5 - 34, "PA", 12, MUTED, anchor="start")
text(cx5, 88, "N", 12, MUTED); text(cx5 - 88, cy5 + 16, "E", 12, MUTED)

# flow arrows between panels
for xa, xb in [(242, 268), (488, 514)]:
    arrow(xa, 200, xb, 200, col=MUTED, w=2, head=9)
arrow(1006, 200, 1030, 200, col=MUTED, w=2, head=9)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       f'<rect width="{W}" height="{H}" fill="#fff"/>' + "".join(out) + "</svg>")
open(sys.argv[1], "w").write(svg)
