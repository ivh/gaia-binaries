"""Fit the images of selections/nss_orbits.ecsv along their DR4 photocentre orbits (nss_orbit_fit.py for each star).

    uv run scripts/nss_orbit_run.py [ROOT] [-j 3]    # -> paths.NSS_ORBITS/<source_id>.ecsv

ROOT holds images/ and the default fits of the same generation (fits/quad), by default paths.FITS. Finished stars are kept.
Then nss_beta_eff.py and nss_orbit_summary.py.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from astropy.table import Table

sys.path.insert(0, str(Path(__file__).parent))
import lsf  # noqa: E402
from fit_jobs import command  # noqa: E402
from full_run import library  # noqa: E402
from paths import FITS, NSS_ORBITS  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("root", nargs="?", default=FITS); ap.add_argument("-j", type=int, default=3)
a = ap.parse_args()
root, out = Path(a.root), Path(NSS_ORBITS)
out.mkdir(parents=True, exist_ok=True)
version, mark = (root / "fits/LSF").read_text().strip(), out / "LSF"
if version != lsf.fit_version() or (mark.exists() and mark.read_text().strip() != version):
    sys.exit(f"{root}/fits ({version}), {out} and the present code ({lsf.fit_version()}) are not of one generation")
mark.write_text(version + "\n")


def one(r):
    sid, dest = int(r["source_id"]), out / f"{r['source_id']}.ecsv"
    if dest.exists():
        return True
    cmd, env = command("nss_orbit_fit.py")
    with (out / f"{sid}.log").open("w") as log:
        subprocess.run([*cmd, str(root / f"images/{r['tile']}/{sid}.parquet"), library(r["g"]), str(root / f"fits/quad/{sid}_joint.ecsv"), str(sid), "--out", str(dest)],
                       env=env | {"GAIA_OFFLINE": "1"}, stdout=log, stderr=subprocess.STDOUT)
    return dest.exists()


if __name__ == "__main__":
    t = Table.read("selections/nss_orbits.ecsv")
    with ThreadPoolExecutor(a.j) as ex:
        ok = list(ex.map(one, t))
    print(f"{sum(ok)} of {len(t)} fitted; failed: {[int(s) for s, k in zip(t['source_id'], ok) if not k]} (see their .log in {out})")
