"""Larger null sample for testing an LSF: low-RUWE stars and NSS nulls, stratified in G, none of them used to derive an LSF.

    uv run scripts/null_sample.py select     # -> selections/nulls_v2.ecsv
    uv run scripts/null_sample.py red        # -> selections/red_v2.ecsv: red stars and long-period variables, for the rule that excludes them (ingest.RED_*)
    uv run scripts/null_sample.py flagged    # -> selections/flagged_v2.ecsv: stars with > 5 % saturated or flagged windows, for the rule that excludes them (qvalue.BAD_MAX)
    uv run scripts/null_sample.py fetch [NAME ...]   # epoch images from our mirror -> data/epoch_image/{nulls_v2,red_v2,flagged_v2}/

lowruwe: 1 % control, RUWE < 1.2, multi-peak <= 2 %, no NSS solution; half of each G bin above the 90th percentile of A_h of single stars, where there are
enough. The NSS nulls lack such shapes. nss: astrometric NSS orbit with a(1+e) < 10 mas (qvalue.null_mask), targets and control. Low-RUWE stars do not
represent targets with a high RUWE, and a few are real pairs; the class in the v1 catalogue is not used for the selection.
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path(__file__).resolve().parent.parent
OUT, IMAGES = ROOT / "selections/nulls_v2.ecsv", ROOT / "data/epoch_image/nulls_v2"
G_BINS, PER_BIN, SEED = [6, 9, 10, 10.5, 11, 11.3, 11.6, 12.2, 12.6, 13], 100, 26


def used_stars(but):
    return {int(m[1]) for d in ("data/epoch_image", "data/lsf_red/images", "data/dpac_check/images") for p in (ROOT / d).rglob("*")
            if p.suffix in (".csv", ".parquet") and (m := re.fullmatch(r"(?:inj\w*_)?(\d{15,19})", p.stem)) and not set(but) & set(p.parts)}


def red():
    """Control stars with BP-RP > 3 or a DR4 long-period variable (never used for an LSF), and targets that the v1 rule made suspect."""
    used, rng, o = used_stars(["red_v2"]), np.random.default_rng(SEED), []
    for name, kinds in (("control", ("red", "lpv")), ("fullrun", ("target",))):
        c = pd.read_parquet(ROOT / f"data/catalogue/{name}.parquet")
        c = c[(c.status == "ok") & (c.bad_frac < 0.05) & (c.n_win >= 150) & ~c.source_id.isin(used) & c.bp_rp.notna()]
        lpv = c.warn.fillna("").str.contains("lpv")
        for kind in kinds:
            q = c[{"red": (c.bp_rp > 3) & ~lpv, "lpv": lpv, "target": c.flag == "red"}[kind]] if kind != "target" else c[c.flag == "red"]
            o.append(q.iloc[rng.permutation(len(q))[:200]].assign(kind=kind, lpv=lpv))
    o = pd.concat(o)[["source_id", "tile", "kind", "lpv", "g", "bp_rp", "ruwe", "mp", "hamp_rel", "ecl_lat", "n_win", "cls", "rho", "f", "q", "dchi2_win"]].reset_index(drop=True)
    print(o.groupby("kind").agg(n=("g", "size"), lpv=("lpv", "sum"), colour=("bp_rp", "median"), g=("g", "median"), suspect_v1=("cls", lambda x: (x == "suspect").sum())).to_string())
    Table.from_pandas(o).write(OUT.with_name("red_v2.ecsv"), overwrite=True)


def select():
    import qvalue
    used = used_stars(["nulls_v2"])
    cat = {k: pd.read_parquet(ROOT / f"data/catalogue/{k}.parquet") for k in ("control", "fullrun")}
    c = cat["control"]
    low = c[(c.ruwe < 1.2) & (c.mp <= 2) & c.nss_type.isna() & (c.bad_frac < 0.05) & (c.status == "ok") & (c.n_win >= 200)]
    nss = pd.concat([x[qvalue.null_mask(x) & (x.n_win >= 200)] for x in cat.values()]).drop_duplicates("source_id")
    rng, o = np.random.default_rng(SEED), []
    for kind, t in (("lowruwe", low), ("nss", nss)):
        t = t[~t.source_id.isin(used)]
        for a, b in zip(G_BINS[:-1], G_BINS[1:]):
            s = t[(t.g >= a) & (t.g < b)]
            parts = [s[s.hamp_rel >= 1], s[~(s.hamp_rel >= 1)]] if kind == "lowruwe" else [s]
            n = min(PER_BIN // len(parts), len(parts[0]))
            for q, m in zip(parts, (n, PER_BIN - n)):
                o.append(q.iloc[rng.permutation(len(q))[:m]].assign(kind=kind))
    o = pd.concat(o)[["source_id", "tile", "kind", "g", "bp_rp", "ruwe", "hamp", "hamp_rel", "ecl_lat", "n_win"]].reset_index(drop=True)
    print(o.assign(high=o.hamp_rel >= 1, red=o.bp_rp > 1.7).groupby(["kind", pd.cut(o.g, G_BINS, right=False)], observed=True).agg(n=("g", "size"), high_Ah=("high", "sum"), red=("red", "sum")).to_string())
    Table.from_pandas(o).write(OUT, overwrite=True)


def flagged(n_null=150, n_clean=100):
    """Nulls of both kinds with > 5 % affected windows and at least n_clean good ones, first all those with > 10 % or G < 11. soar: speckle pairs with any affected window."""
    rng, o, cat = np.random.default_rng(SEED), [], {}
    for k, x in (("fullrun", "xmatch"), ("control", "xmatch_control")):
        n = pd.read_parquet(ROOT / f"data/{x}/gates.parquet").set_index("source_id")
        c = pd.read_parquet(ROOT / f"data/catalogue/{k}.parquet")
        c = c.assign(n_clean=c.source_id.map(n.n_win - n.n_bad), n_sat=c.source_id.map(n.n_sat))
        cat[k] = c[(c.bad_frac > 0) & (c.g >= 5.6) & (c.n_clean >= n_clean) & (c.bp_rp < 2.6)]
    t, c = cat["fullrun"], cat["control"]
    for kind, q in (("nss", t[t.nss_type.isin(["Orbital", "AstroSpectroSB1"]) & (t.nss_rmax < 10)]),
                    ("lowruwe", c[(c.ruwe < 1.2) & (c.mp <= 2) & c.nss_type.isna()])):
        q = q[q.bad_frac > 0.05]
        q = q.iloc[rng.permutation(len(q))]
        first = (q.bad_frac > 0.1) | (q.g < 11)
        o.append(pd.concat([q[first], q[~first]])[:n_null].assign(kind=kind))
    o.append(t[t.source_id.isin(Table.read(ROOT / "selections/soar.ecsv")["source_id"])].assign(kind="soar"))
    o = pd.concat(o)[["source_id", "tile", "kind", "g", "bp_rp", "ruwe", "hamp_rel", "ecl_lat", "n_win", "n_clean", "n_sat", "bad_frac"]].reset_index(drop=True)
    print(o.groupby("kind").agg(n=("g", "size"), g=("g", "median"), bright=("g", lambda x: (x < 11).sum()), bad=("bad_frac", "median"), over5=("bad_frac", lambda x: (x > 0.05).sum()),
                                over20=("bad_frac", lambda x: (x > 0.2).sum()), clean=("n_clean", "median"), saturated=("n_sat", lambda x: (x > 0).sum())).round(3).to_string())
    Table.from_pandas(o).write(OUT.with_name("flagged_v2.ecsv"), overwrite=True)


def fetch():
    from full_run import from_mirror
    for name in sys.argv[2:] or ("nulls_v2", "red_v2", "flagged_v2"):
        t, t0, bad = Table.read(OUT.with_name(f"{name}.ecsv")), time.time(), []
        for i, r in enumerate(t):
            bad += from_mirror(str(r["tile"]), [int(r["source_id"])], IMAGES.with_name(name))
            if i % 200 == 199:
                print(f"{name}: {i + 1}/{len(t)}, {time.time() - t0:.0f} s, missing {len(bad)}", flush=True)
        print(name, "done, missing:", bad)


if __name__ == "__main__":
    {"select": select, "red": red, "flagged": flagged, "fetch": fetch}[sys.argv[1]]()
