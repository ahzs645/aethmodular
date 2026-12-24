"""Experimental workflow 14 backend for an NVIDIA GPU. No torch dependency."""

import ctypes as c
from contextlib import ExitStack
from importlib.metadata import distribution
from pathlib import Path
import time
import numpy as np
from scipy.optimize import nnls

P = c.c_void_p
Z = c.c_size_t
ref = c.byref


def compile_gpu(arch, channels):
    """Build machine code for this device and this grid without an external nvcc."""
    if channels not in (398, 1591):
        raise ValueError("CUDA supports 398 or 1591 wavenumbers")

    lib = next(
        f.locate()
        for f in distribution("nvidia-cuda-nvrtc-cu12").files
        if str(f).endswith("/libnvrtc.so.12")
    )
    nv = c.CDLL(str(lib))
    p = P()
    code = (
        f"#define PMF_CHANNELS {channels}\n".encode()
        + Path(__file__).with_name("pmf.cu").read_bytes()
    )
    if nv.nvrtcCreateProgram(ref(p), code, b"pmf.cu", 0, None, None):
        raise RuntimeError("NVRTC initialization failed")
    try:
        options = (c.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture=sm_{arch}".encode())
        err = nv.nvrtcCompileProgram(p, len(options), options)
        size = Z()
        nv.nvrtcGetProgramLogSize(p, ref(size))
        log = c.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(p, log)
        if err:
            raise RuntimeError(log.value.decode())
        if nv.nvrtcGetCUBINSize(p, ref(size)) or not size.value:
            raise RuntimeError("No compiled GPU module")
        binary = c.create_string_buffer(size.value)
        if nv.nvrtcGetCUBIN(p, binary):
            raise RuntimeError("Cannot read compiled GPU module")
        return binary
    finally:
        nv.nvrtcDestroyProgram(ref(p))


class GPU:
    """One device in the calling thread. Uses the CUDA driver API."""

    def __init__(self, stack, channels):
        self.channels = channels
        self.driver = c.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        dev = c.c_int()
        self.call("cuDeviceGet", ref(dev), 0)
        name = c.create_string_buffer(128)
        self.call("cuDeviceGetName", name, len(name), dev)
        major, minor = c.c_int(), c.c_int()
        self.call("cuDeviceComputeCapability", ref(major), ref(minor), dev)
        arch = 10 * major.value + minor.value
        print("GPU", name.value.decode(), "SM", arch, flush=True)
        binary = compile_gpu(arch, channels)
        ctx = P()
        self.call("cuDevicePrimaryCtxRetain", ref(ctx), dev)
        stack.callback(self.call, "cuDevicePrimaryCtxRelease_v2", dev)
        self.call("cuCtxPushCurrent_v2", ctx)
        stack.callback(self.call, "cuCtxPopCurrent_v2", ref(ctx))
        module, self.function = P(), P()
        self.call("cuModuleLoadData", ref(module), binary)
        stack.callback(self.call, "cuModuleUnload", module)
        self.call("cuModuleGetFunction", ref(self.function), module, b"pmf")
        # Query the exact byte count from the compiled kernel. Attribute IDs
        # follow cuda.h (MAX_SHARED_MEMORY_PER_BLOCK_OPTIN and MAX_DYNAMIC_SHARED_SIZE_BYTES).
        address, size, required, available = P(), Z(), c.c_int(), c.c_int()
        self.call("cuModuleGetGlobal_v2", ref(address), ref(size), module, b"pmf_state_size")
        if size.value != c.sizeof(required):
            raise RuntimeError("Invalid CUDA state size")
        self.call("cuMemcpyDtoH_v2", ref(required), address, size)
        self.call("cuDeviceGetAttribute", ref(available), 97, dev)
        self.shared = required.value
        if not 0 < self.shared <= available.value:
            raise RuntimeError(
                f"Need {self.shared} bytes of shared memory per block. "
                f"This GPU supports {available.value}. Use --engine rust for this grid."
            )
        if self.shared > 48 * 1024:
            self.call("cuFuncSetAttribute", self.function, 8, self.shared)

    def call(self, name, *args):
        rc = getattr(self.driver, name)(*args)
        if rc:
            reason = c.c_char_p()
            self.driver.cuGetErrorString(rc, ref(reason))
            raise RuntimeError(f"{name} failed ({rc}): {reason.value}")

    def __call__(self, inputs, limit, outputs):
        validate_buffers(self.channels, inputs, outputs)
        with ExitStack() as stack:
            ptrs = []
            for a in inputs + outputs:
                p = P()
                self.call("cuMemAlloc_v2", ref(p), Z(a.nbytes))
                stack.callback(self.call, "cuMemFree_v2", p)
                ptrs.append(p)
            for p, a in zip(ptrs, inputs):
                self.call("cuMemcpyHtoD_v2", p, P(a.ctypes.data), Z(a.nbytes))
            args = ptrs[:5] + [c.c_double(limit)] + ptrs[5:]
            params = (P * len(args))(*(c.addressof(a) for a in args))
            t = time.perf_counter()
            self.call(
                "cuLaunchKernel",
                self.function,
                len(inputs[2]),
                1,
                1,
                128,
                1,
                1,
                self.shared,
                None,
                params,
                None,
            )
            self.call("cuCtxSynchronize")
            self.seconds = time.perf_counter() - t
            for p, a in zip(ptrs[5:], outputs):
                self.call("cuMemcpyDtoH_v2", P(a.ctypes.data), p, Z(a.nbytes))


def validate_buffers(channels, inputs, outputs):
    """Validate every allocation before the raw pointer interface is used."""
    if channels not in (398, 1591) or len(inputs) != 5 or len(outputs) != 3:
        raise ValueError("Invalid CUDA buffer layout")
    b = len(inputs[2])
    expected = [
        (101, channels),
        (channels, 101),
        (b, channels),
        (b, 101, 5),
        (b, channels, 5),
        (b, 6, 101, 5),
        (b, 6, channels, 5),
        (b, 8),
    ]
    if (
        not 1 <= b <= 1512
        or any(
            a.shape != shape or a.dtype != np.float64 or not a.flags.c_contiguous
            for a, shape in zip(inputs + outputs, expected)
        )
        or not all(a.flags.writeable for a in outputs)
    ):
        raise ValueError("Invalid CUDA buffer layout")


def solve(run, data, ids, limit, start, seeds, align):
    """Return workflow 14 arrays in the original set, seed and rotation order."""
    ids = np.asarray(ids)
    n = len(ids)
    channels = run.channels
    if not 1 <= n <= 504 or data.X.shape != (101, channels) or len(seeds) != 3:
        raise ValueError("Expected 1..504 sets with 101 filters and three starts")
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("Invalid Huber threshold")
    x = np.ascontiguousarray(data.X, dtype=np.float64)
    u = data.error(ids)
    if (
        u.shape != (n, channels)
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or np.min(u) <= 0
    ):
        raise ValueError("Invalid spectra or uncertainty")
    starts = [start(x, u, seed) for seed in seeds]
    inputs = [
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (x, x.T, np.tile(u, (3, 1)), *(np.concatenate(z) for z in zip(*starts)))
    ]
    if [a.shape for a in inputs[3:]] != [(3 * n, 101, 5), (3 * n, channels, 5)]:
        raise ValueError("Wrong start shape")
    G, H, info = (
        np.empty((n * 3, 6, 101, 5)),
        np.empty((n * 3, 6, channels, 5)),
        np.empty((n * 3, 8)),
    )
    run(inputs, limit, [G, H, info])
    if (
        not np.isfinite(info).all()
        or np.min(info[:, 2:]) <= 0
        or not np.isin(info[:, 1], [0.0, 1.0]).all()
        or not np.isfinite(G).all()
        or not np.isfinite(H).all()
    ):
        raise ValueError("Nonfinite GPU result or invalid objective")
    scores = batch_scores(data, G, H, align)

    def shape(a):
        return a.reshape(3, n, *a.shape[1:]).swapaxes(0, 1)

    return dict(
        sets=ids,
        objective=shape(info[:, 2]),
        iterations=shape(info[:, 0].astype(int)),
        converged=shape(info[:, 1].astype(bool)),
        rise=shape((100 * (info[:, 2:] / info[:, 2:3] - 1)).astype(np.float32)),
        scores=shape(scores),
    )


def batch_scores(data, G, H, align):
    """Vectorize profile alignment and correlations. Keep the same SciPy NNLS call per state."""
    K, V = data.K, data.V
    mass = K.sum(axis=1) * V
    centered = K - K.mean(axis=0)
    reference_norm = np.sqrt((centered**2).sum(0))
    reference_square = (K**2).sum()
    out = np.empty((len(G), 6, 8), dtype=np.float32)
    for lo in range(0, len(G), 64):
        sl = slice(lo, lo + 64)
        g, h = G[sl].reshape(-1, 101, 5), H[sl].reshape(-1, H.shape[2], 5)
        order, cosine = align(data.F, h)
        A = np.take_along_axis(g, order[:, None, :], axis=2)
        coef = np.stack([nnls(a, mass)[0] for a in A])
        fit = A * coef[:, None, :] / V[None, :, None]
        shares = 100 * fit.sum(axis=1) / fit.sum(axis=(1, 2))[:, None]
        misfit = np.sqrt(((fit - K) ** 2).sum(axis=(1, 2)) / reference_square)
        fit -= fit.mean(axis=1, keepdims=True)
        norm = np.sqrt((fit**2).sum(axis=1)) * reference_norm
        corr = np.divide(
            (fit * centered).sum(axis=1), norm, out=np.zeros_like(norm), where=norm > 0
        )
        out[sl] = np.column_stack((misfit, corr.min(axis=1), cosine, shares)).reshape(-1, 6, 8)
    return out
