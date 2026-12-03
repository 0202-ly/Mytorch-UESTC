"""MyTorch P1 CUDA col2im (Conv2d backward input gradient; forward-only wrapper).

This is an opt-in, self-written CUDA C++ gather kernel, NOT a CuPy fallback.
Public signature mirrors mytorch.function._col2im() exactly for A/B patching.
Supports float32/float64 CuPy col matrices, NCHW, symmetric integer stride/pad,
dilation=1. Uses current CUDA stream without host-device copies or sync.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import cupy as cp

_DLL_PATH = Path(__file__).with_name("col2im_gather.dll")
_INT32_MAX = (1 << 31) - 1
_SYMBOLS = {cp.dtype("float32"): "mt_col2im_gather_f32",
            cp.dtype("float64"): "mt_col2im_gather_f64"}


@lru_cache(maxsize=1)
def _load_dll():
    if not _DLL_PATH.is_file():
        raise FileNotFoundError(
            f"col2im CUDA DLL not found: {_DLL_PATH}. Build it with:\n"
            r"nvcc -O3 -std=c++14 -shared mytorch\cuda\col2im_gather.cu "
            r"-o mytorch\cuda\col2im_gather.dll"
        )
    lib = ctypes.CDLL(str(_DLL_PATH))
    for name in _SYMBOLS.values():
        try:
            fn = getattr(lib, name)
        except AttributeError as exc:
            raise RuntimeError(f"col2im DLL missing required export: {name}") from exc
        # 2 device pointers, 8 signed 32-bit parameters, current stream pointer.
        fn.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


def col2im_cuda(col, input_shape, kernel_h, kernel_w, stride=1, padding=0, xp=None):
    """Return NCHW dx from col [N*OH*OW, C*KH*KW], on the current CUDA stream.

    A strict CUDA path: no automatic CuPy reference fallback. Noncontiguous
    col inputs are made contiguous, preserving the exact element ordering.
    """
    if xp is not None and xp is not cp:
        raise RuntimeError("col2im_cuda requires xp=cupy and a GPU array")
    if not isinstance(col, cp.ndarray):
        raise TypeError("col must be a CuPy ndarray")
    if col.ndim != 2:
        raise ValueError(f"col must be 2-D, got shape={col.shape}")
    if col.dtype not in _SYMBOLS:
        raise TypeError(f"CUDA col2im supports float32 and float64; got {col.dtype}")
    if len(input_shape) != 4:
        raise ValueError(f"input_shape must be (N,C,H,W), got {input_shape!r}")
    try:
        N, C, H, W = (int(v) for v in input_shape)
        KH, KW = int(kernel_h), int(kernel_w)
        s, p = int(stride), int(padding)
    except (TypeError, ValueError) as exc:
        raise TypeError("col2im dimensions/stride/padding must be integers") from exc
    if min(N, C, H, W, KH, KW, s) <= 0 or p < 0:
        raise ValueError("N,C,H,W,KH,KW,stride must be > 0 and padding >= 0")
    if max(N, C, H, W, KH, KW, s, p) > _INT32_MAX:
        raise OverflowError("col2im scalar parameters exceed int32 ABI")
    OH = (H + 2 * p - KH) // s + 1
    OW = (W + 2 * p - KW) // s + 1
    if OH <= 0 or OW <= 0 or max(OH, OW) > _INT32_MAX:
        raise ValueError("invalid col2im convolution output geometry")
    expected = (N * OH * OW, C * KH * KW)
    if tuple(col.shape) != expected:
        raise ValueError(f"col shape mismatch: expected {expected}, got {col.shape}")
    # The native kernel uses int64 global element offsets, while scalar shape
    # and strides are carried as int32. Fail loudly for oversized tensors.
    if max(N * C * H * W, N * OH * OW * C * KH * KW) > _INT32_MAX:
        raise OverflowError("col2im data buffers exceed supported 2^31-1 elements")

    with cp.cuda.Device(col.device.id):
        col_c = cp.ascontiguousarray(col)
        out = cp.empty((N, C, H, W), dtype=col.dtype)
        fn = getattr(_load_dll(), _SYMBOLS[col.dtype])
        code = fn(
            ctypes.c_void_p(col_c.data.ptr),
            ctypes.c_void_p(out.data.ptr),
            N, C, H, W, KH, KW, s, p,
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
        )
        if code:
            try:
                msg = cp.cuda.runtime.getErrorString(code)
                msg = msg.decode("utf8", "replace") if isinstance(msg, bytes) else str(msg)
            except Exception:
                msg = f"CUDA error {code}"
            raise RuntimeError(f"mt_col2im_gather launch failed: {msg}")
        return out
