"""Load the local Rust CPU build of the five-source solver. No PyTorch dependency."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np


def library():
    name = {"win32": "pmf5.dll", "darwin": "libpmf5.dylib"}.get(sys.platform, "libpmf5.so")
    folder = Path(__file__).resolve().parent
    try:
        lib = ct.CDLL(str(folder / "target" / "release" / name))
    except OSError as exc:
        raise RuntimeError(
            f"Build the PMF library first: cargo build --release --locked --manifest-path {folder / 'Cargo.toml'}"
        ) from exc
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.pmf_fit.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        array,
        array,
        array,
        array,
        ct.c_double,
        array,
    ]
    lib.pmf_fit.restype = ct.c_int
    return lib


def fit(lib, x, u, g, h, limit):
    """One start and five successive rotations. Check the buffer layout before calling the C ABI."""
    n, m = x.shape
    if u.shape != (m,) or g.shape != (n, 5) or h.shape != (m, 5):
        raise ValueError("Incompatible input or initial factor dimensions")
    states_g = np.zeros((6, n, 5))
    states_h = np.zeros((6, m, 5))
    states_g[0], states_h[0] = g, h
    # First two slots are the iteration count and convergence flag, then one Q per state.
    info = np.zeros(8)
    status = lib.pmf_fit(n, m, x, u, states_g, states_h, limit or 0.0, info)
    if status or not np.isfinite(info).all() or info[2] <= 0:
        raise ValueError(f"Invalid PMF input or objective (Rust status {status})")
    return states_g, states_h, info


def align(reference, spectra):
    """Match each of the six states by summed profile cosine with the same tie order as workflow 14."""
    import itertools

    def unit_norm(array, axis):
        norm = np.linalg.norm(array, axis=axis, keepdims=True)
        return np.divide(array, norm, out=np.zeros_like(array), where=norm > 0)

    cosine = unit_norm(reference, 1) @ unit_norm(spectra, 1)
    orders = np.asarray(list(itertools.permutations(range(5))))
    each = cosine[:, np.arange(5), orders]
    best = each.sum(2).argmax(1)
    return orders[best], each[np.arange(len(best)), best].min(1)
