"""Full run: fetch epoch images tile by tile from the DZA mirror and fit every source.

    DZA_MAX_MBPS=5 uv run scripts/full_run.py fetch LIST.ecsv ROOT [--max-tiles N]
    uv run scripts/full_run.py fit LIST.ecsv ROOT [-j 6] [--delete-images]
    uv run scripts/full_run.py status LIST.ecsv ROOT

LIST: source_id, g, tile, sorted by tile (scripts/target_list.py). Fetching is resumable per tile
(ROOT/fetched/<tile>.done) and stops after three consecutive failed tiles (circuit breaker), so that a
struggling mirror is not hammered. Fitting runs joint_fit.py with the linear and the quadratic model for every
fetched source, with the template library for its magnitude range; with --delete-images the epoch images of a
source are removed once both fits exist (3.5 MB per source; only the results are kept).
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import dza  # noqa: E402

# template library and noise model per magnitude range (Sect. "Fainter and redder targets" of the paper)
LIBRARIES = [(11.0, "data/epoch_image/templates_all"), (99.0, "data/epoch_image/templates_faint_all")]


def library(g):
    return next(lib for gmax, lib in LIBRARIES if g < gmax)


def by_tile(t):
    out = {}
    for s, g, tile in zip(t["source_id"], t["g"], t["tile"]):
        out.setdefault(str(tile), []).append((int(s), float(g)))
    return out


def fetch(a):
    root = Path(a.root); (root / "fetched").mkdir(parents=True, exist_ok=True)
    tiles = by_tile(Table.read(a.list))
    fails, n = 0, 0
    for tile, srcs in tiles.items():
        mark = root / "fetched" / f"{tile}.done"
        if mark.exists():
            continue
        t0 = time.time()
        try:
            dza.fetch("EpochImage", [s for s, _ in srcs], root / "images" / tile)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"tile {tile}: FAILED ({type(e).__name__}: {e}); {fails} in a row", flush=True)
            if fails >= 3:
                sys.exit("three consecutive tiles failed: stopping (circuit breaker)")
            time.sleep(300 * fails)
            continue
        fails = 0
        mark.touch(); n += 1
        print(f"tile {tile}: {len(srcs)} sources in {time.time() - t0:.0f} s", flush=True)
        if a.max_tiles and n >= a.max_tiles:
            break


def fit(a):
    root = Path(a.root)
    tiles = by_tile(Table.read(a.list))
    jobs = []
    for tile, srcs in tiles.items():
        if not (root / "fetched" / f"{tile}.done").exists():
            continue
        for sid, g in srcs:
            img = root / "images" / tile / f"{sid}.parquet"
            for model in ("lin", "quad"):
                out = root / "fits" / model / f"{sid}_joint.ecsv"
                if not out.exists() and img.exists():
                    jobs.append((sid, g, img, model, out))

    def run(job):
        sid, g, img, model, out = job
        out.parent.mkdir(parents=True, exist_ok=True)
        link = out.parent / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
        cmd = ["nice", "-n", "10", "uv", "run", str(Path(__file__).parent / "joint_fit.py"), str(link), library(g), "--noplot"]
        if model == "quad":
            cmd.append("--quad")
        with open(out.parent / f"{sid}.log", "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        link.unlink(missing_ok=True)
        if a.delete_images and all((root / "fits" / m / f"{sid}_joint.ecsv").exists() for m in ("lin", "quad")):
            img.unlink(missing_ok=True)

    print(f"{len(jobs)} fits to run", flush=True)
    with ThreadPoolExecutor(a.j) as ex:
        for k, _ in enumerate(ex.map(run, jobs)):
            if (k + 1) % 500 == 0:
                print(f"{k + 1}/{len(jobs)} fits done", flush=True)


def status(a):
    root = Path(a.root)
    tiles = by_tile(Table.read(a.list))
    nt = sum((root / "fetched" / f"{t}.done").exists() for t in tiles)
    ns = sum(len(s) for t, s in tiles.items() if (root / "fetched" / f"{t}.done").exists())
    nf = {m: len(list((root / "fits" / m).glob("*_joint.ecsv"))) for m in ("lin", "quad")}
    print(f"tiles fetched {nt}/{len(tiles)}, sources {ns}/{sum(len(s) for s in tiles.values())}, fits {nf}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "fit", "status"]); ap.add_argument("list"); ap.add_argument("root")
    ap.add_argument("--max-tiles", type=int, default=0); ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--delete-images", action="store_true")
    a = ap.parse_args()
    {"fetch": fetch, "fit": fit, "status": status}[a.cmd](a)
