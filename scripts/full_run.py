"""Full run: fetch epoch images tile by tile from the DZA mirror and fit every source.

    DZA_MAX_MBPS=5 [DZA_PAUSE=5] uv run scripts/full_run.py fetch LIST.ecsv ROOT [--max-tiles N]
    uv run scripts/full_run.py fit LIST.ecsv ROOT [-j 6] [--follow]
    uv run scripts/full_run.py status LIST.ecsv ROOT

ROOT/<fits>/LSF records the LSF and window selection. Resuming a different generation there is refused.
All fits use LIST.g to predict saturation. Fits with the first LSF need the code of git tag v1.

For the compiled window profiler, run uv run scripts/fit_native.py once on the fitting machine.
GAIA_FIT_BACKEND=native requires it, numpy forces the reference implementation. By default the fitter
uses the compiled version when available. Jobs are scheduled largest first, one process per source,
sharing setup and seeds when both models are pending.

LIST: source_id, g, tile, sorted by tile (scripts/target_list.py). Fetching is resumable per tile
(ROOT/fetched/<tile>.done) and stops after three consecutive failed tiles (circuit breaker), so that a
struggling mirror is not hammered. Fitting runs joint_fit.py with the linear and the quadratic model for every
fetched source, with the template library for its magnitude range; epoch images are kept (3.5 MB per source)
for re-runs. A fit that writes no result leaves fits/<model>/<sid>.failed and is not retried (delete the markers
to retry). With --follow, fit keeps polling for newly fetched tiles until every tile of LIST is fetched and fitted.
"""
import argparse
import os
import shutil
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

import pyarrow.parquet as pq
import requests
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import dza  # noqa: E402

# template library and noise model per magnitude range (Sect. "Fainter and redder targets" of the paper)
LIBRARIES = [(11.0, "data/epoch_image/templates_all"), (99.0, "data/epoch_image/templates_faint_all")]
# seconds of quiet between tiles, on top of the DZA_MAX_MBPS cap
PAUSE = float(os.environ.get("DZA_PAUSE", "5"))
MIRROR = os.environ.get("GAIA_IMAGE_MIRROR", "https://neon.physics.uu.se/gaia-dr4-binaries/images")   # public address: www.astro.uu.se, a proxy for it. <tile>/<source_id>.parquet, our targets and controls
# the scheduler piled most fits onto one socket (same fit 9.6 s vs 16.2 s): alternate them over the NUMA nodes
# (all of them, or those in GAIA_NODES, e.g. 1,2,3)
NODES = sorted(int(p.name[4:]) for p in Path("/sys/devices/system/node").glob("node[0-9]*")) if shutil.which("numactl") else []
if os.environ.get("GAIA_NODES"):
    NODES = [n for n in NODES if n in {int(x) for x in os.environ["GAIA_NODES"].split(",")}]


def library(g):
    return next(lib for gmax, lib in LIBRARIES if g < gmax)


def by_tile(t):
    out = {}
    for s, g, tile in zip(t["source_id"], t["g"], t["tile"]):
        out.setdefault(str(tile), []).append((int(s), float(g)))
    return out


def from_mirror(tile, sids, outdir):
    """download one parquet file per source from our own mirror; returns the sources it does not have or could not give"""
    outdir.mkdir(parents=True, exist_ok=True)
    left = []
    for sid in sids:
        out = outdir / f"{sid}.parquet"
        if out.exists():
            continue
        part = out.with_suffix(".part")
        try:
            with requests.get(f"{MIRROR}/{tile}/{sid}.parquet", timeout=60) as r:
                r.raise_for_status()
                part.write_bytes(r.content)
            if not (pq.read_table(part, columns=["source_id"])["source_id"].to_numpy() == sid).all():
                raise ValueError("wrong source in the file")
            part.rename(out)
        except Exception as e:  # noqa: BLE001
            part.unlink(missing_ok=True)
            print(f"{sid}: not from {MIRROR} ({type(e).__name__}: {str(e)[:100]})", flush=True)
            left.append(sid)
    return left


def fetch(a):
    root = Path(a.root); (root / "fetched").mkdir(parents=True, exist_ok=True)
    tiles = by_tile(Table.read(a.list))
    fails, n = 0, 0
    for k, (tile, srcs) in enumerate(tiles.items()):
        if k % a.shards != a.shard:
            continue
        mark = root / "fetched" / f"{tile}.done"
        if mark.exists():
            continue
        t0 = time.time()
        try:
            sids = [s for s, _ in srcs]
            left = sids if a.source == "dza" else from_mirror(tile, sids, root / "images" / tile)
            if left:
                dza.fetch("EpochImage", left, root / "images" / tile)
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
        if left:
            time.sleep(PAUSE)   # courtesy to DZA
        if a.max_tiles and n >= a.max_tiles:
            break


def pending(root, tiles, models=("lin", "quad"), fits="fits"):
    jobs = []
    for tile, srcs in tiles.items():
        if not (root / "fetched" / f"{tile}.done").exists():
            continue
        for sid, g in srcs:
            img = root / "images" / tile / f"{sid}.parquet"
            todo = []
            for model in models:
                d = root / fits / model
                if not (d / f"{sid}_joint.ecsv").exists() and not (d / f"{sid}.failed").exists():
                    todo.append(model)
            if todo and img.exists():
                jobs.append((sid, g, img, todo))
    # Parquet size tracks the window count. Don't leave the long tail for the last few cores.
    jobs.sort(key=lambda job: job[2].stat().st_size * len(job[3]), reverse=True)
    return jobs


def fit(a):
    import fit_jobs
    import fit_native
    from lsf import fit_version

    root = Path(a.root)
    tiles = by_tile(Table.read(a.list))
    native = fit_native.load()
    print("Window profiler:", "native" if native else "NumPy", flush=True)
    dest = root / a.fits
    for model in a.models:
        (dest / model).mkdir(parents=True, exist_ok=True)

    workers = SimpleQueue()
    for k in range(a.j):
        workers.put(fit_jobs.Worker(NODES[k % len(NODES)] if NODES else None))

    def run(job):
        sid, g, img, models = job
        dirs = {m: dest / m for m in models}
        worker = workers.get()
        try:
            rc = worker.run(img, library(g), dirs, ["--noplot", *a.extra.split(), f"--g={g}"], sid, colours)
        finally:
            workers.put(worker)
        if rc in (-signal.SIGTERM, -signal.SIGINT):
            return  # the run is being stopped: fit this source again next time
        for d in dirs.values():
            if not (d / f"{sid}_joint.ecsv").exists():
                (d / f"{sid}.failed").write_text(f"exit {rc}\n")

    version = fit_version()  # one LSF and window selection per directory of fits
    if version == "v1":
        sys.exit("GAIA_RELEASE_LSF selects LSF v1: use the code of git tag v1")
    mark = dest / "LSF"
    if not mark.exists():
        old = any(next((dest / m).glob("*_joint.ecsv"), None) for m in a.models)
        mark.write_text(("v1" if old else version) + "\n")
    if mark.read_text().strip() != version:
        sys.exit(f"{dest} holds fits with LSF {mark.read_text().strip()}, this run would use {version}: use another ROOT")
    print("LSF:", version, flush=True)
    if not a.follow:
        unmarked = sum(len(s) for t, s in tiles.items() if not (root / "fetched" / f"{t}.done").exists())
        absent = sum(not (root / "images" / t / f"{sid}.parquet").exists() for t, s in tiles.items() for sid, _ in s)
        if unmarked or absent:
            print(f"WARNING: skipping {unmarked} sources in tiles that are not marked as fetched, {absent} sources have no image", flush=True)

    colours = None
    while True:
        jobs = pending(root, tiles, a.models, a.fits)
        if jobs:
            if colours is None:
                colours = fit_jobs.colours()
            print(f"{sum(len(job[3]) for job in jobs)} fits for {len(jobs)} sources", flush=True)
            with ThreadPoolExecutor(a.j) as ex:
                for k, _ in enumerate(ex.map(run, jobs, buffersize=max(256, 8 * a.j)), 1):
                    if k % 500 == 0:
                        print(f"{k}/{len(jobs)} sources done", flush=True)
            continue
        if not a.follow or all((root / "fetched" / f"{t}.done").exists() for t in tiles):
            break
        time.sleep(300)
    for _ in range(a.j):
        workers.get().close()


def status(a):
    root = Path(a.root)
    tiles = by_tile(Table.read(a.list))
    nt = sum((root / "fetched" / f"{t}.done").exists() for t in tiles)
    ns = sum(len(s) for t, s in tiles.items() if (root / "fetched" / f"{t}.done").exists())
    nf = {m: len(list((root / a.fits / m).glob("*_joint.ecsv"))) for m in a.models}
    nfail = {m: len(list((root / a.fits / m).glob("*.failed"))) for m in a.models}
    print(f"tiles fetched {nt}/{len(tiles)}, sources {ns}/{sum(len(s) for s in tiles.values())}, fits {nf}, failed {nfail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "fit", "status"]); ap.add_argument("list"); ap.add_argument("root")
    ap.add_argument("--max-tiles", type=int, default=0); ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--follow", action="store_true")
    # parallel fetchers (single-stream reads are latency-bound): run --shard 0..N-1 --shards N, each with
    # DZA_MAX_MBPS = total cap / N
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    # refits: e.g. --models lin --fits fits_wide --extra=--wide
    ap.add_argument("--models", nargs="+", choices=["lin", "quad"], default=["lin", "quad"]); ap.add_argument("--fits", default="fits")
    ap.add_argument("--source", choices=["mirror", "dza"], default="mirror", help="fetch: our mirror first and DZA for what it lacks, or DZA only")
    ap.add_argument("--extra", default="", help="extra joint_fit arguments")
    a = ap.parse_args()
    {"fetch": fetch, "fit": fit, "status": status}[a.cmd](a)
