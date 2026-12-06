"""Parse the USNO Sixth Orbit Catalog (orb6orbits.txt) and compute relative positions.

    uv run scripts/orb6.py data/orb6orbits.txt   -> data/orb6_close_2017.ecsv

Fixed-width columns per orb6format.txt (T = 1-based start column).
"""

import sys

import numpy as np
from astropy.table import Table


def fld(line, t, n):
    return line[t - 1:t - 1 + n].strip()


def num(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse(fn):
    rows = []
    for line in open(fn, encoding="latin-1"):
        if len(line) < 230 or not line[:2].isdigit():
            continue
        P, pu = num(fld(line, 81, 12)), line[92]
        a, au = num(fld(line, 106, 9)), line[114]
        T0, tu = num(fld(line, 163, 12)), line[174]
        P = {"d": P / 365.25, "y": P, "c": P * 100}.get(pu, np.nan)
        a = {"a": a, "m": a / 1000}.get(au, np.nan)
        T0 = {"y": T0, "d": 2000.0 + (T0 + 2400000 - 2451545.0) / 365.25,
              "m": 2000.0 + (T0 + 2400000.5 - 2451545.0) / 365.25, "c": T0 * 100}.get(tu, np.nan)
        ra_s, de_s = line[0:9], line[9:18]
        ra = 15 * (int(ra_s[0:2]) + int(ra_s[2:4]) / 60 + float(ra_s[4:9]) / 3600)
        sg = -1 if de_s[0] == "-" else 1
        dec = sg * (int(de_s[1:3]) + int(de_s[3:5]) / 60 + float(de_s[5:9]) / 3600)
        rows.append(dict(wds=fld(line, 20, 10), name=fld(line, 31, 14), hip=fld(line, 59, 6),
                         ra=ra, dec=dec, v1=num(fld(line, 67, 5)), v2=num(fld(line, 74, 5)),
                         P=P, a=a, i=num(fld(line, 126, 8)), Node=num(fld(line, 144, 8)), T0=T0,
                         e=num(fld(line, 188, 8)), omega=num(fld(line, 206, 8)),
                         last=num(fld(line, 229, 4)), grade=num(fld(line, 234, 1)), ref=fld(line, 238, 8)))
    return Table(rows=rows)


def rho_theta(t, epoch):
    """Relative position of B wrt A (theta from N through E, rho in arcsec) at decimal year epoch."""
    n = 2 * np.pi / t["P"]
    M = n * (epoch - t["T0"])
    E = np.array(M, dtype=float)
    for _ in range(50):
        E = E - (E - t["e"] * np.sin(E) - M) / (1 - t["e"] * np.cos(E))
    X, Y = np.cos(E) - t["e"], np.sqrt(1 - t["e"] ** 2) * np.sin(E)
    w, O, i = np.deg2rad(t["omega"]), np.deg2rad(t["Node"]), np.deg2rad(t["i"])
    A = t["a"] * (np.cos(w) * np.cos(O) - np.sin(w) * np.sin(O) * np.cos(i))
    B = t["a"] * (np.cos(w) * np.sin(O) + np.sin(w) * np.cos(O) * np.cos(i))
    F = t["a"] * (-np.sin(w) * np.cos(O) - np.cos(w) * np.sin(O) * np.cos(i))
    G = t["a"] * (-np.sin(w) * np.sin(O) + np.cos(w) * np.cos(O) * np.cos(i))
    x, y = A * X + F * Y, B * X + G * Y  # x = north, y = east
    return np.hypot(x, y), np.rad2deg(np.arctan2(y, x)) % 360


if __name__ == "__main__":
    t = parse(sys.argv[1])
    print(len(t), "orbits parsed")
    t["rho2017"], t["theta2017"] = rho_theta(t, 2017.5)
    r15, _ = rho_theta(t, 2015.0)
    r20, _ = rho_theta(t, 2020.0)
    t["rho_min"] = np.minimum.reduce([r15, t["rho2017"], r20])
    t["rho_max"] = np.maximum.reduce([r15, t["rho2017"], r20])
    sel = ((t["grade"] <= 2) & (t["v1"] < 11.5) & ((t["v2"] - t["v1"]) < 2.5)
           & (t["rho_max"] > 0.05) & (t["rho_min"] < 0.13) & (t["rho2017"] > 0.04))
    s = t[sel]
    s.sort("rho2017")
    print(len(s), "selected")
    s.write("data/orb6_close_2017.ecsv", overwrite=True)
    s["name", "hip", "v1", "v2", "P", "a", "e", "grade", "rho2017", "theta2017", "rho_min", "rho_max", "ref"].pprint(max_lines=60, max_width=200)
