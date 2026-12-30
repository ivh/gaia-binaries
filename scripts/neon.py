"""Run the full refit on the server that also hosts the website. Someone logged in there starts and stops it; nothing is started from outside.

    uv run scripts/neon.py manifest                    # on the laptop: checksums of the input lists -> selections/neon_inputs.sha256 (commit it)
    uv run scripts/neon.py setup --images DIR [--status DIR] [--nodes 1,2,3] [-j 24]     # once; DIR/<tile>/<source_id>.parquet
    uv run scripts/neon.py check                       # inputs, code, compiler, images, disk; required before start
    uv run scripts/neon.py bench                       # speed with all workers, native against NumPy, projected time
    uv run scripts/neon.py start default|wide|maps [--foreground]     # systemd user service, resumes after a reboot; --foreground for tmux
    uv run scripts/neon.py status | stop
    uv run scripts/neon.py pack default|wide           # one archive with checksum, to be copied back

Stage default: both models for targets and control. Stage wide: the --wide refits, both models, for data/targets/v2/{refit,control}_wide_q.ecsv, which
finalize.py --no-wide makes on the laptop from the default fits. Fits go to data/fullrun_v2 and data/fullrun_v2_control.
Stage maps: the residual maps of the website (site_plots.py) for the final catalogue, in html/plots_v2, from the lists paths.MAPS of finalize.py. Nothing to pack:
the web server reads them there.

Everything else on the machine goes first: idle CPU and I/O class, a CPU quota, a memory limit and one of the four dies (NUMA nodes) left free. During a run
status.json is renewed every five minutes in the --status folder, and check and bench write their output there (for the web server; counts, load and log lines without paths). The code and the LSF must not change
during a run, as every fit reads them again: the run stops if they do, and does not resume with other code.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import paths

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG, CHECKED = ROOT / "data/neon.json", ROOT / "data/neon_checked.json"
MANIFEST = ROOT / "selections/neon_inputs.sha256"
UNIT = "gaia-fits.service"
UNIT_FILE = Path.home() / ".config/systemd/user" / UNIT
CODE = [*(f"scripts/{x}" for x in ("joint_fit.py", "lsf.py", "lsf_v2_release.py", "window_quality.py", "fit_solutions.py", "fit_errors.py", "fit_native.py", "fit_windows.c",
                                   "fit_jobs.py", "fit_worker.py", "full_run.py")), "lsf/v2/gaia_dr4_empirical_lsf_v2_bright.fits", "lsf/v2/gaia_dr4_empirical_lsf_v2_faint.fits", "uv.lock"]
DATA = paths.FITS
STAGES = {"default": [(paths.TARGETS, DATA, []), (paths.CONTROL, f"{DATA}_control", [])],
          "wide": [(paths.WIDE, DATA, ["--fits", "fits_wide", "--extra=--wide"]),
                   (paths.WIDE_CONTROL, f"{DATA}_control", ["--fits", "fits_wide", "--extra=--wide"])]}
MAPS = {"maps": [(paths.MAPS, DATA, []), (paths.MAPS_CONTROL, f"{DATA}_control", [])]}
EVERY, MIN_FREE_GB, KB_PER_STAR = 300, 20, 60  # fits 16 kB, maps 42 kB


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_hash():
    return hashlib.sha256("".join(sha(ROOT / x) for x in CODE).encode()).hexdigest()[:16]


def config():
    if not CONFIG.exists():
        sys.exit("run setup first")
    return json.loads(CONFIG.read_text())


def fits_dir(root, extra):
    return ROOT / root / (extra[1] if extra else "fits")


def environment(c):
    env = os.environ | {"GAIA_FIT_BACKEND": "native", "GAIA_NODES": ",".join(map(str, c["nodes"])), "PYTHONUNBUFFERED": "1"}
    env.pop("GAIA_RELEASE_LSF", None)
    return env


def manifest(a):
    files = sorted({"data/colours.ecsv", *(x for s in (STAGES | MAPS).values() for x, *_ in s)})
    MANIFEST.write_text("".join(f"{sha(ROOT / f)}  {f}\n" for f in files if (ROOT / f).exists()))
    print(MANIFEST.read_text(), end="")


def setup(a):
    images = Path(a.images).resolve()
    if not images.is_dir():
        sys.exit(f"no folder {images}")
    for root in (DATA, f"{DATA}_control"):
        link = ROOT / root / "images"
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(images)
    nodes = [int(x) for x in a.nodes.split(",")] if a.nodes else []
    CONFIG.write_text(json.dumps(dict(j=a.j, nodes=nodes, status=str(Path(a.status).resolve()) if a.status else None), indent=1))
    print(CONFIG.read_text())


def images_of(lst, root):
    """tile markers for full_run.py where all images of the tile are complete; returns the number of stars and the missing ones"""
    from full_run import by_tile
    from astropy.table import Table
    tiles, base = by_tile(Table.read(ROOT / lst)), ROOT / root
    (base / "fetched").mkdir(exist_ok=True)

    def bad(job):
        tile, sid = job
        try:
            with open(base / "images" / tile / f"{sid}.parquet", "rb") as f:
                f.seek(-4, 2)
                return f.read() != b"PAR1"
        except OSError:
            return True

    jobs = [(t, s) for t, srcs in tiles.items() for s, _ in srcs]
    with ThreadPoolExecutor(16) as ex:
        missing = [j for j, b in zip(jobs, ex.map(bad, jobs, chunksize=256)) if b]
    holes = {t for t, _ in missing}
    for t in tiles:
        mark = base / "fetched" / f"{t}.done"
        mark.unlink(missing_ok=True) if t in holes else mark.touch()
    return len(jobs), missing


def publish(c, **fields):
    """status.json in the data folder and in the --status folder"""
    for d in {ROOT / DATA, Path(c["status"] or ROOT / DATA)}:
        tmp = d / ".status.tmp"
        tmp.write_text(json.dumps(dict(updated=now(), **fields), indent=1))
        tmp.chmod(0o644)
        tmp.replace(d / "status.json")


def narrator(c, stage):
    """print, and publish all lines so far"""
    lines = []

    def tell(text, state="running"):
        print(text, flush=True)
        lines.extend(clean(text).splitlines())
        publish(c, stage=stage, state=state, load=[round(x, 1) for x in os.getloadavg()], log=lines)
    return tell


def check(a):
    c, bad = config(), []
    if c["status"] and not os.access(c["status"], os.W_OK):
        sys.exit("the status folder cannot be written")
    tell = narrator(c, "check")
    tell("started")

    def say(ok, text):
        tell(("ok      " if ok else "FAILED  ") + text)
        if not ok:
            bad.append(text)

    CHECKED.unlink(missing_ok=True)
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    changed = git("status", "--porcelain", "--untracked-files=no")
    say(not changed, f"code {git('rev-parse', '--short', 'HEAD')} on {git('branch', '--show-current')}, unchanged" + (f": {changed}" if changed else ""))
    known = dict(reversed(x.split()) for x in MANIFEST.read_text().splitlines())
    stages = {s: jobs for s, jobs in (STAGES | MAPS).items() if all((ROOT / x).exists() for x, *_ in jobs) or s == "default"}
    for f in ["data/colours.ecsv", *(x for jobs in stages.values() for x, *_ in jobs)]:
        p = ROOT / f
        say(p.exists() and sha(p) == known.get(f), f"checksum of {f}")
    import fit_native
    if not fit_native.library_path().exists():
        if shutil.which(os.environ.get("CC", "cc")):
            fit_native.build()
    say(fit_native.library_path().exists(), "compiled fitter")
    r = subprocess.run([sys.executable, "-m", "unittest", "tests.test_fast_fit", "tests.test_window_selection"], cwd=ROOT, capture_output=True, text=True)
    say(r.returncode == 0, "tests, among them compiled against NumPy fitter" + ("" if r.returncode == 0 else "\n" + r.stderr[-1500:]))
    stars = 0
    for lst, root, _ in STAGES["default"]:
        if (ROOT / lst).exists():
            n, missing = images_of(lst, root)
            stars += n
            out = ROOT / root / "missing.txt"
            out.write_text("".join(f"{t} {s}\n" for t, s in missing))
            say(not missing, f"images of {lst}: {n - len(missing)} of {n}" + (f", the others in {out.relative_to(ROOT)}. Fetch: uv run scripts/full_run.py fetch {lst} {root}" if missing else ""))
    d = os.statvfs(ROOT / DATA)
    need = MIN_FREE_GB + stars * KB_PER_STAR / 1e6
    say(d.f_bavail * d.f_frsize / 1e9 > need, f"disk: {d.f_bavail * d.f_frsize / 1e9:.0f} GB free, {need:.0f} needed")
    say(not d.f_files or d.f_favail > 4 * stars, f"disk: {d.f_favail} free inodes, {4 * stars} needed")
    have = {int(p.name[4:]) for p in Path("/sys/devices/system/node").glob("node[0-9]*")}
    say(set(c["nodes"]) <= have or not have, f"NUMA nodes {c['nodes']} of {sorted(have)}")
    say(not c["nodes"] or bool(shutil.which("numactl")), "numactl")
    group = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/cgroup.controllers")
    tell(f"info    cgroup controllers for the service (cpu, io and memory limits work only if listed): {group.read_text().strip() if group.exists() else 'none'}")
    tell(f"info    load {[round(x, 1) for x in os.getloadavg()]} on {os.cpu_count()} CPUs")
    if bad:
        tell(f"{len(bad)} problems", "failed")
        sys.exit(1)
    CHECKED.write_text(json.dumps(dict(code=code_hash(), commit=git("rev-parse", "--short", "HEAD"), stars=stars, at=now())))
    tell("ready", "finished")


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def checked():
    k = json.loads(CHECKED.read_text()) if CHECKED.exists() else {}
    if k.get("code") != code_hash():
        sys.exit("run check first (not done, failed, or the code has changed since)")
    return k


def maps_cmd(lst, root, c):
    pin = ["numactl", f"--cpunodebind={','.join(map(str, c['nodes']))}"] if c["nodes"] else []
    return [*pin, sys.executable, str(HERE / "site_plots.py"), lst, root, paths.PLOTS, "-j", str(c["j"])]


def rows(lst):
    if lst.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_metadata(ROOT / lst).num_rows
    from astropy.table import Table
    return len(Table.read(ROOT / lst))


def same_catalogue():
    """site_plots.py skips existing maps, so all of a folder must come from the same catalogue"""
    out, mark = ROOT / paths.PLOTS, ROOT / DATA / "maps.sha256"
    now_ = "".join(sha(ROOT / x) + "\n" for x, *_ in MAPS["maps"])
    if out.exists() and any(out.iterdir()) and (not mark.exists() or mark.read_text() != now_):
        sys.exit(f"{paths.PLOTS} holds maps of another catalogue: remove or rename it first")
    mark.write_text(now_)


def full_run_cmd(lst, root, extra, j):
    return [sys.executable, str(HERE / "full_run.py"), "fit", str(lst), str(root), "-j", str(j), *extra]


def bench(a):
    """random stars, which give the projection, and the largest of a bigger sample (many transits), which give the longest fits"""
    import numpy as np
    from astropy.table import Table, vstack
    c, k = config(), checked()
    tell = narrator(c, "bench")
    tell("started")
    rng, base = np.random.default_rng(1), ROOT / "data/bench_neon"
    if base.exists():
        shutil.rmtree(base)
    lists = [Table.read(ROOT / lst)["source_id", "g", "tile"] for lst, *_ in STAGES["default"]]
    t = vstack(lists, metadata_conflicts="silent")
    path = lambda r: ROOT / DATA / "images" / str(r["tile"]) / f"{r['source_id']}.parquet"  # noqa: E731
    t = t[rng.permutation(len(t))[:a.n + 4000]]
    big = sorted(t[a.n:], key=lambda r: path(r).stat().st_size)[-24:]
    sets = {"random": t[:a.n], "large": Table(rows=big, names=t.colnames), "random_numpy": t[:a.n // 6]}
    sec, res = {}, {}
    for name, s in sets.items():
        root = base / name
        (root / "fetched").mkdir(parents=True)
        (root / "images").symlink_to((ROOT / DATA / "images").resolve())
        for tile in set(map(str, s["tile"])):
            (root / "fetched" / f"{tile}.done").touch()
        s.write(root / "list.ecsv")
        env = environment(c) | ({"GAIA_FIT_BACKEND": "numpy"} if "numpy" in name else {})
        t0 = time.time()
        with (root / "run.log").open("w") as log:
            subprocess.run(["nice", "-n", "19", *full_run_cmd(root / "list.ecsv", root, [], c["j"])], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        sec[name] = time.time() - t0
        res[name] = {f.name: Table.read(f)[0] for m in ("lin", "quad") for f in (root / "fits" / m).glob("*_joint.ecsv")}
        n_fail = len(list(root.glob("fits/*/*.failed")))
        tell(f"{name:13s} {len(s):4d} stars  {sec[name]:6.0f} s  {sec[name] * c['j'] / len(s):5.1f} worker-seconds per star  {n_fail} failed fits")
    both = {m: ([Table.read(base / x / "fits" / m / f"{i}_joint.ecsv")["chi2"][0] for i in sets["random_numpy"]["source_id"] if all((base / y / "fits" / m / f"{i}_joint.ecsv").exists() for y in ("random", "random_numpy"))]
                for x in ("random", "random_numpy")) for m in ("lin", "quad")}
    for m, (x, y) in both.items():
        d = np.abs(np.array(x) - np.array(y))
        tell(f"native against NumPy, {m}: {len(d)} fits, largest difference of chi2 {d.max():.2g}")
    tell(f"most transits among the large ones: {max((int(r['n_tr']) for r in res['large'].values()), default=0)}")
    tell(f"projected for {k['stars']} stars with {c['j']} workers: {k['stars'] * sec['random'] / len(sets['random']) / 86400:.1f} days", "finished")


def service(stage, c):
    """The unit stays enabled until the stage is finished or stopped, so that it resumes after a reboot."""
    return f"""[Unit]
Description=Gaia pair fits ({stage})

[Service]
WorkingDirectory={ROOT}
ExecStart={sys.executable} {HERE / 'neon.py'} _work {stage}
Environment=PATH={os.environ['PATH']}
Nice=19
CPUSchedulingPolicy=idle
IOSchedulingClass=idle
CPUWeight=1
IOWeight=1
CPUQuota={100 * (c['j'] + 1)}%
MemoryHigh={2 * c['j']}G
MemoryMax={3 * c['j']}G
OOMScoreAdjust=900
TimeoutStopSec=60
Restart=no

[Install]
WantedBy=default.target
"""


def systemctl(*x, **k):
    return subprocess.run(["systemctl", "--user", *x], **k)


def start(a):
    c = config()
    checked()
    if missing := [x for x, *_ in (STAGES | MAPS)[a.stage] if not (ROOT / x).exists()]:
        sys.exit("missing: " + ", ".join(missing))
    if a.stage in MAPS:
        same_catalogue()
    if a.foreground:
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
        return work(a)
    if systemctl("is-active", "-q", UNIT).returncode == 0:
        sys.exit("already running")
    UNIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    UNIT_FILE.write_text(service(a.stage, c))
    systemctl("daemon-reload", check=True)
    systemctl("enable", "--now", UNIT, check=True)
    linger = subprocess.run(["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"], capture_output=True, text=True).stdout.strip()
    print("started" + ("" if linger == "yes" else ". It will end when you log out unless you run: loginctl enable-linger"))


def stop(a):
    systemctl("disable", "--now", UNIT, check=True)
    print("stopped; start resumes where it was")


def count(stage):
    """fits by model, or maps, from the folders, without opening them"""
    if stage in MAPS:
        d = ROOT / paths.PLOTS
        return dict(maps=sum(e.name.endswith(".rmap") for e in os.scandir(d)) if d.exists() else 0)
    o = dict(lin=0, quad=0, failed=0)
    for _, root, extra in STAGES[stage]:
        for m in ("lin", "quad"):
            d = fits_dir(root, extra) / m
            if d.exists():
                for e in os.scandir(d):
                    o[m] += e.name.endswith("_joint.ecsv")
                    o["failed"] += e.name.endswith(".failed")
    return o


def clean(text):
    return text.replace(str(ROOT), ".").replace(str(Path.home()), "~").replace(platform.node(), "server")


def report(c, stage, state, total, history):
    n = count(stage)
    history.append((time.time(), n["maps" if stage in MAPS else "lin"]))
    del history[:-13]  # the rate of the last hour
    (t0, n0), (t1, n1) = history[0], history[-1]
    rate = 3600 * (n1 - n0) / (t1 - t0) if t1 > t0 else None
    log = ROOT / DATA / "run.log"
    mem = {x.split(":")[0]: int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines()} if Path("/proc/meminfo").exists() else {}
    publish(c, stage=stage, state=state, stars=total, **n, stars_per_hour=rate and round(rate), hours_left=round((total - n1) / rate, 1) if rate else None,
             workers=c["j"], load=[round(x, 1) for x in os.getloadavg()], memory_free_gb=round(mem.get("MemAvailable", 0) / 1e6), disk_free_gb=round(shutil.disk_usage(ROOT / DATA).free / 1e9),
             **{x: v for x, v in json.loads(CHECKED.read_text()).items() if x in ("commit", "code")}, log=clean(log.read_text()).splitlines()[-12:] if log.exists() else [])


def work(a):
    c, k = config(), checked()
    jobs, history, state = (STAGES | MAPS)[a.stage], [], "running"
    total = sum(rows(x) for x, *_ in jobs)
    current = None

    def end(*_):
        raise SystemExit("stopped")

    signal.signal(signal.SIGTERM, end)
    try:
        with (ROOT / DATA / "run.log").open("a") as log:
            for lst, root, extra in jobs:
                log.write(f"{now()} {a.stage}: {lst}\n"); log.flush()
                # a session of its own, so that all fits can be ended together
                current = subprocess.Popen(maps_cmd(lst, root, c) if a.stage in MAPS else full_run_cmd(lst, root, extra, c["j"]), cwd=ROOT, env=environment(c), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while current.poll() is None:
                    report(c, a.stage, state, total, history)
                    if code_hash() != k["code"]:
                        state = "stopped: the code or the LSF changed during the run"
                        raise SystemExit(state)
                    try:
                        current.wait(EVERY)
                    except subprocess.TimeoutExpired:
                        pass
                if current.returncode:
                    state = f"failed: exit {current.returncode}, see run.log"
                    raise SystemExit(state)
        state = "finished"
        if UNIT_FILE.exists():
            systemctl("disable", UNIT)
    except SystemExit as e:
        state = str(e)
        raise
    finally:
        if current and current.poll() is None:
            os.killpg(current.pid, signal.SIGTERM)
            current.wait()
        report(c, a.stage, state, total, history)


def status(a):
    f = ROOT / DATA / "status.json"
    print(f.read_text() if f.exists() else "nothing has run yet")


def read_ahead(folder, skip=()):
    """Get many small files into memory in the order in which they were written. One by one in the order of their names, each needs a seek on a spinning disk."""
    files = sorted((e.inode(), e.path) for e in os.scandir(folder) if e.is_file() and not e.name.endswith(tuple(skip)))

    def read(chunk):
        for _, p in chunk:
            with open(p, "rb", buffering=0) as f:
                f.read()

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(read, (files[i:i + 200] for i in range(0, len(files), 200))))
    return len(files)


def pack(a):
    """fits, failures and logs of one stage and the tile markers, without which ingest.py takes no fit; stops if fits are missing, unless --partial (then without logs and
    under another name, also while the stage is running)"""
    sources = [(root, fits_dir(root, extra)) for _, root, extra in STAGES[a.stage]]
    f = ROOT / DATA / "status.json"
    if not a.partial and (not f.exists() or (s := json.loads(f.read_text()))["stage"] != a.stage or s["state"] != "finished"):
        sys.exit("this stage has not finished (--partial packs what is there)")
    out = ROOT / f"data/fits_v2_{a.stage}{'_partial' if a.partial else ''}.tar.zst"
    keep = lambda t: None if a.partial and t.name.endswith(".log") else t  # noqa: E731
    tmp = out.with_suffix(".part")
    for _, d in sources:
        for m in ("lin", "quad"):
            if (d / m).exists():
                t0 = time.time()
                print(f"{d.name}/{m}: {read_ahead(d / m, ['.log'] if a.partial else [])} files read in {time.time() - t0:.0f} s", flush=True)
    with tarfile.open(tmp, "w:zst") as t:
        for root, d in sources:
            for d in (d, ROOT / root / "fetched"):
                if d.exists():
                    t.add(d, arcname=d.relative_to(ROOT), filter=keep)
    tmp.rename(out)
    Path(f"{out}.sha256").write_text(f"{sha(out)}  {out.name}\n")
    print(f"{out} ({out.stat().st_size / 1e9:.2f} GB) and {out.name}.sha256\nUnpack on the laptop in the project folder: tar -xf {out.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("manifest", "check", "status", "stop"):
        sub.add_parser(name)
    p = sub.add_parser("setup"); p.add_argument("--images", required=True); p.add_argument("--status"); p.add_argument("--nodes", default="1,2,3"); p.add_argument("-j", type=int, default=24)
    p = sub.add_parser("bench"); p.add_argument("-n", type=int, default=480)
    for name in ("start", "_work", "pack"):
        p = sub.add_parser(name); p.add_argument("stage", choices=STAGES if name == "pack" else STAGES | MAPS)
        if name == "start":
            p.add_argument("--foreground", action="store_true")
        if name == "pack":
            p.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    dict(manifest=manifest, setup=setup, check=check, bench=bench, start=start, status=status, stop=stop, pack=pack, _work=work)[a.cmd](a)


if __name__ == "__main__":
    main()
