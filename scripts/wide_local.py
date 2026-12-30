"""Wide refits on this machine, while the server still makes the default fits: images from our mirror, 10 workers, both models.

    caffeinate -is uv run scripts/wide_local.py [-j 10]      # runs until data/wide_local/finish exists and nothing is left; can be stopped and repeated

Work: all lists data/wide_local/{targets,control}*.ecsv (columns of the full-run lists), in the order of their names, also those added while it runs. Fits go to
FITS/fits_wide and FITS_control/fits_wide as from full_run.py --fits fits_wide --extra=--wide. Lists may be provisional: ingest.py takes only the stars of paths.WIDE. Images are deleted after the fit.
"""
import argparse
import json
import queue
import threading
import time
from pathlib import Path

from astropy.table import Table

import fit_jobs
import fit_native
import paths
from full_run import from_mirror, library
from lsf import fit_version

WORK = Path("data/wide_local")
MODELS = ("lin", "quad")


def dirs(sample):
    return {m: Path(paths.FITS + ("_control" if sample == "control" else "")) / "fits_wide" / m for m in MODELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=10); ap.add_argument("--downloads", type=int, default=6)
    a = ap.parse_args()
    assert fit_native.load() is not None, "build the compiled fitter first: uv run scripts/fit_native.py"
    for s in ("targets", "control"):
        for d in dirs(s).values():
            d.mkdir(parents=True, exist_ok=True)
        mark = dirs(s)["lin"].parent / "LSF"
        if mark.exists() and mark.read_text().strip() != fit_version():
            raise SystemExit(f"{mark.parent}: fits of another generation")
        mark.write_text(fit_version() + "\n")
    colours, seen, n = fit_jobs.colours(), set(), dict(todo=0, done=0, failed=0, no_image=0)
    wanted, ready, lock, end, t0 = queue.SimpleQueue(), queue.Queue(maxsize=400), threading.Lock(), threading.Event(), time.time()

    def count(k, by=1):
        with lock:
            n[k] += by

    def download():
        while not end.is_set():
            try:
                job = wanted.get(timeout=2)
            except queue.Empty:
                continue
            sample, sid, g, tile = job
            if from_mirror(tile, [sid], WORK / "images") and from_mirror(tile, [sid], WORK / "images"):
                count("no_image"); count("todo", -1)
            else:
                ready.put(job)

    def fit():
        w = fit_jobs.Worker()
        while not end.is_set():
            try:
                sample, sid, g, _ = ready.get(timeout=2)
            except queue.Empty:
                continue
            img, d = WORK / f"images/{sid}.parquet", dirs(sample)
            rc = w.run(img, library(g), d, ["--noplot", "--wide", f"--g={g}"], sid, colours)
            if rc in (-15, -2):
                break
            if not all((x / f"{sid}_joint.ecsv").exists() for x in d.values()):
                count("failed")
                for x in d.values():
                    if not (x / f"{sid}_joint.ecsv").exists():
                        (x / f"{sid}.failed").write_text(f"exit {rc}\n")
            img.unlink(missing_ok=True)
            count("done"); count("todo", -1)
        w.close()

    for f, k in ((download, a.downloads), (fit, a.j)):
        for _ in range(k):
            threading.Thread(target=f).start()
    try:
        history = []
        while True:
            for lst in sorted([*WORK.glob("targets*.ecsv"), *WORK.glob("control*.ecsv")]):
                if lst in seen:
                    continue
                seen.add(lst); sample, new = lst.name.split("_")[0].split(".")[0], 0
                d = dirs(sample)
                for r in Table.read(lst):
                    sid = int(r["source_id"])
                    if (sample, sid) in seen or all((x / f"{sid}_joint.ecsv").exists() or (x / f"{sid}.failed").exists() for x in d.values()):
                        continue
                    seen.add((sample, sid)); wanted.put((sample, sid, float(r["g"]), str(r["tile"]))); new += 1
                count("todo", new)
                print(f"{time.strftime('%a %H:%M')} {lst.name}: {new} stars to fit", flush=True)
            history = [*history, (time.time(), n["done"])][-31:]
            (x0, y0), (x1, y1) = history[0], history[-1]
            rate = 3600 * (y1 - y0) / (x1 - x0) if x1 > x0 else 0
            (WORK / "status.json").write_text(json.dumps(dict(at=time.strftime("%a %H:%M:%S"), **n, waiting_for_fit=ready.qsize(), stars_per_hour=round(rate), hours_left=round(n["todo"] / rate, 1) if rate else None)))
            if not n["todo"] and (WORK / "finish").exists():
                break
            time.sleep(20)
    finally:
        end.set()
    print("finished", n, f"{(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
