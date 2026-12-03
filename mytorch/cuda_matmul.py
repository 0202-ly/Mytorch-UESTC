"""MyTorch: explicitly selected CUDA C++ GEMM kernels (forward only).

Call from MatMul.forward(a, b, backend='shared16').  No process-global backend.
'cupy' path uses the existing xp.matmul (NumPy on CPU, CuPy on GPU).
The custom kernels require 2-D C-contiguous float32 CuPy arrays.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

_EXPORTS = {
    "naive": "mt_matmul_naive_f32",
    "tiled16": "mt_matmul_tiled_f32",
    "shared16": "mt_matmul_shared16_f32",
    "tiled32": "mt_matmul_tiled32_f32",  # optional symbol in PPT-final DLL
    "shared32": "mt_matmul_shared32_f32",
}
_DLL_PATH = Path(__file__).resolve().parent / "cuda" / "matmul_bench.dll"
_MAX_INT = (1 << 31) - 1  # Kernel offsets currently use int.

DEFAULT_CUDA_GEMM_IMPL = "shared32"


def resolve_matmul_backend(backend):
    if backend == "cuda":
        return DEFAULT_CUDA_GEMM_IMPL

    if backend == "cupy" or backend in _EXPORTS:
        return backend

    raise ValueError(
        f"Unknown MatMul backend: {backend}"
    )



@lru_cache(maxsize=1)
def _load_dll():
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(
            f"CUDA DLL not found: {_DLL_PATH}. "
            "Build matmul_bench_kernels.cu using nvcc -O2 -lineinfo "
            "-std=c++14 -shared matmul_bench_kernels.cu -o matmul_bench.dll"
        )
    dll = ctypes.CDLL(str(_DLL_PATH))
    for export in _EXPORTS.values():
        if hasattr(dll, export):
            fn = getattr(dll, export)
            fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            fn.restype = ctypes.c_int
    return dll


def matmul_forward(a, b, xp, *, backend="cupy"):
    """Return ndarray without changing autograd or relying on global settings.

    backend='cupy'   : original xp.matmul (CPU NumPy, GPU CuPy).
    backend='shared16': invoke our C++/CUDA DLL on current CuPy stream.
    Alternatives: 'naive', 'tiled16', 'tiled32', 'shared32'.

    Explicit custom requests fail loudly for unsupported inputs rather than
    silently falling back to CuPy, ensuring the benchmark is meaningful.
    """
    backend = resolve_matmul_backend(backend)

    if backend == "cupy":
        return xp.matmul(a, b)
    if backend not in _EXPORTS:
        raise ValueError(f"Unknown MatMul backend {backend!r}; choose 'cupy' or {', '.join(_EXPORTS)}")
    if cp is None or xp is not cp:
        raise RuntimeError("Custom CUDA MatMul requires a CUDA/CuPy Tensor (CPU is not supported)")
    if not isinstance(a, cp.ndarray) or not isinstance(b, cp.ndarray):
        raise TypeError("Custom CUDA MatMul requires CuPy ndarray inputs")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Custom CUDA MatMul supports only 2-D matrices; use backend='cupy' for batched matmul")
    if a.dtype != np.float32 or b.dtype != np.float32:
        raise TypeError("Custom CUDA MatMul supports only float32; use backend='cupy' otherwise")
    if not (a.flags.c_contiguous and b.flags.c_contiguous):
        raise ValueError("Custom CUDA MatMul requires C-contiguous inputs; use cupy.ascontiguousarray first")
    m, k = (int(v) for v in a.shape)
    kb, n = (int(v) for v in b.shape)
    if k != kb:
        raise ValueError(f"matmul dimension mismatch: {a.shape} @ {b.shape}")
    if min(m, k, n) <= 0:
        raise ValueError("Custom CUDA MatMul requires positive dimensions")
    if max(m * k, k * n, m * n) > _MAX_INT:
        raise OverflowError("Custom CUDA MatMul int32 indices cannot handle these matrix sizes")
    if a.device.id != b.device.id:
        raise ValueError("Custom CUDA MatMul requires inputs on the same GPU")

    with cp.cuda.Device(a.device.id):
        c = cp.empty((m, n), dtype=cp.float32)
        stream = cp.cuda.get_current_stream()
        symbol = _EXPORTS[backend]
        dll = _load_dll()
        try:
            fn = getattr(dll, symbol)
        except AttributeError as exc:
            raise RuntimeError(f"DLL does not export {symbol}; rebuild PPT-final DLL") from exc
        code = fn(
            ctypes.c_void_p(a.data.ptr),
            ctypes.c_void_p(b.data.ptr),
            ctypes.c_void_p(c.data.ptr),
            m, n, k,
            ctypes.c_void_p(stream.ptr),
        )
        if code != 0:
            try:
                message = cp.cuda.runtime.getErrorString(code)
                if isinstance(message, bytes):
                    message = message.decode("utf-8", errors="replace")
            except Exception:
                message = f"CUDA error {code}"
            raise RuntimeError(f"{symbol} kernel launch failed: {message}")
        return c


