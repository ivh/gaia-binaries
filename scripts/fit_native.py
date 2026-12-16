"""Optional accelerator for joint_fit. Build once with uv run scripts/fit_native.py."""
import ctypes as ct
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().with_name("fit_windows.c")
FLAGS = ["-O3", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared"]

# Some builds of NumPy use fused multiply-add for einsum. Match the rounding
# of the two projection contractions without fusing ordinary array operations.
probe = np.zeros((1, 18, 2))
probe[0, :2] = [[-1, 1], [1 + 2**-27, 1 - 2**-27]]
if np.einsum("wik,wil->wkl", probe, probe)[0, 0, 1] != 0:
    FLAGS.append("-DEINSUM_FMA")


def library_path():
    key = hashlib.sha256(SOURCE.read_bytes() + str(FLAGS).encode()).hexdigest()[:16]
    return SOURCE.parent / "__pycache__" / f"fit_windows-{platform.system()}-{platform.machine()}-{key}.so"


def build():
    dest = library_path()
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        lib = Path(tmp) / dest.name
        subprocess.run([os.environ.get("CC", "cc"), *FLAGS, str(SOURCE), "-o", str(lib), "-lm"], check=True)
        lib.replace(dest)
    return dest


def load():
    backend = os.environ.get("GAIA_FIT_BACKEND", "auto")
    if backend == "numpy":
        return None
    if backend not in ("auto", "native"):
        raise ValueError(f"unknown GAIA_FIT_BACKEND={backend}")
    if not SOURCE.exists() or not library_path().exists():
        if backend == "native":
            raise RuntimeError("build the native fitter first: uv run scripts/fit_native.py")
        return None
    lib = ct.CDLL(str(library_path()))
    array = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    mask = np.ctypeslib.ndpointer(np.bool_, flags="C_CONTIGUOUS")
    i, d = ct.c_int, ct.c_double
    lib.profile.argtypes = [i, i, d, d, *([array] * 7), d, array, i, mask, i, i, array, array, array]
    lib.profile.restype = None
    lib.normal.argtypes = [i, i, d, d, array, array, array, array, d, d, d, array, array, i, *([array] * 5)]
    lib.normal.restype = None
    lib.project.argtypes = [i, i, array, array, array]
    lib.project.restype = None
    return lib


def profile(lib, tab, deriv, origin, scale, x, p, weights, pk, sep, f, x0, search, count, steps, converge):
    nw, ng = tab.shape
    if (ng < 2 or deriv.shape != tab.shape or x.shape != p.shape or weights.shape != p.shape
            or p.shape != (nw, 18) or pk.shape != (nw,) or sep.shape != (nw,) or x0.shape != (nw,)
            or search.shape != (nw,) or count < 1 or steps < 0):
        raise ValueError("invalid native profile dimensions or step count")
    flux, residual = np.empty(nw), np.empty_like(p)
    lib.profile(nw, ng, origin, scale, x, p, weights, tab, deriv, pk, np.ascontiguousarray(sep, float), f,
                np.linspace(0, 1, count), count, search, steps, converge, x0, flux, residual)
    return flux, residual


def jacobian(lib, tab, deriv, origin, scale, u, sep, f, df, flux, sw, geom):
    nw, ng = tab.shape
    npar = geom.shape[1]
    if (ng < 2 or deriv.shape != tab.shape or u.shape != (nw, 18) or sw.shape != u.shape
            or sep.shape != (nw,) or flux.shape != (nw,) or geom.shape != (nw, npar) or npar not in (5, 7)):
        raise ValueError("invalid native Jacobian dimensions")
    G = np.empty((nw, 18, 2))
    J = np.empty((nw * 18, npar))
    gg = np.zeros((nw, 2, 2))
    gj = np.zeros((nw, 2, npar))
    lib.normal(nw, ng, origin, scale, tab, deriv, u, sep, f, df, (1 + f) ** 2,
               flux, sw, npar, geom, G, J, gg, gj)
    lib.project(nw, npar, G, np.linalg.solve(gg, gj), J)
    return J


if __name__ == "__main__":
    print(build())
