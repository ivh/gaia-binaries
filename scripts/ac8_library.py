"""Rebuild one empirical library and its noise calibration with the centre eight AC columns."""
import os
import pickle
import sys
import time
from pathlib import Path

import lsf as L

BASE = Path("data/ac8")
TEMPLATES = {"bright": "templates_all", "faint": "templates_faint_all"}


def build(name):
    start = time.monotonic()
    out = BASE / f"{name}.pkl"
    if out.exists():
        raise FileExistsError(out)
    inputs = Path("data/epoch_image") / TEMPLATES[name]
    files = L.template_files(inputs)
    wins = [w for path in files for w in L.read_windows(path, ac_trim=2)]
    def report(*msg):
        print(name, round(time.monotonic() - start, 1), *msg, flush=True)
    report(len(files), "template stars", len(wins), "windows")
    lsfs = L.build_lsf_set(wins)
    report("base")
    report("first noise", L.calibrate_noise(wins, lsfs))
    lsfs = (*lsfs, L.build_corrections(wins, lsfs))
    report("corrections")
    noise = L.calibrate_noise(wins, lsfs)
    report("final noise", noise)
    temp = out.with_suffix(".tmp")
    temp.write_bytes(pickle.dumps(dict(lsfs=lsfs, noise=noise, ac_trim=2, windows=len(wins),
                                       templates=[p.name for p in files])))
    temp.replace(out)


if __name__ == "__main__":
    os.environ["GAIA_OFFLINE"] = "1"
    BASE.mkdir(parents=True, exist_ok=True)
    build(sys.argv[1])
