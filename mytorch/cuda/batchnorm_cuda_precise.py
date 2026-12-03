"""Opt-in precision-first CUDA BatchNorm2d training forward.

Place this and batchnorm_cuda_precise.dll in mytorch/cuda/.
Switch just one import in BatchNorm2dOp.forward to use this variant.
No Tensor, modules, or backward-V2 changes are required.
"""

import ctypes
import math
from pathlib import Path

import cupy as cp

_LIB = None
_INT32_MAX = 2**31 - 1


def _load_lib():
    global _LIB
    if _LIB is None:
        path = Path(__file__).with_name("batchnorm_cuda_precise.dll")
        if not path.is_file():
            raise FileNotFoundError(
                f"CUDA DLL not found: {path}; compile batchnorm_cuda_precise.cu first"
            )
        lib = ctypes.CDLL(str(path))
        fn = lib.mt_batchnorm_train_precise_f32
        fn.argtypes = (
            [ctypes.c_void_p] * 12  # 10 FP32 arrays + 2 FP64 scratch arrays
            + [ctypes.c_int] * 4
            + [ctypes.c_double] * 2
            + [ctypes.c_void_p]
        )
        fn.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _check_channel_array(name, arr, c, device_id):
    if not isinstance(arr, cp.ndarray):
        raise TypeError(f"{name} must be a CuPy array")
    if arr.dtype != cp.float32 or not arr.flags.c_contiguous:
        raise ValueError(f"{name} must be contiguous float32")
    if arr.shape not in ((c,), (1, c, 1, 1)):
        raise ValueError(f"{name} shape must be (C,) or (1,C,1,1), got {arr.shape}")
    if arr.device.id != device_id:
        raise ValueError(f"{name} is on a different CUDA device")


def batchnorm_train_cuda(x, gamma, beta, running_mean, running_var,
                         *, eps=1e-5, momentum=0.1):
    """Return (y, x_hat, mean, var, inv_std), FP32 and CUDA NCHW.

    Performs two-pass FP64 statistics and center/scale, then stores FP32
    results. Updates running_mean/running_var in place. Uses current stream.
    """
    if not isinstance(x, cp.ndarray):
        raise TypeError("x must be a CuPy array")
    if x.ndim != 4 or x.dtype != cp.float32 or not x.flags.c_contiguous:
        raise ValueError("x must be contiguous float32 NCHW")

    n, c, h, w = map(int, x.shape)
    if min(n, c, h, w) <= 0 or max(n, c, h, w) > _INT32_MAX:
        raise ValueError("NCHW dimensions invalid")
    if h * w > _INT32_MAX or n * h * w > _INT32_MAX:
        raise ValueError("channel reduction too large")
    if (n * c * h * w + 255) // 256 > _INT32_MAX:
        raise ValueError("output too large for 1D CUDA grid")
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError("eps must be finite and > 0")
    if not (math.isfinite(momentum) and 0 <= momentum <= 1):
        raise ValueError("momentum must be between 0 and 1")

    for name, arr in (
        ("gamma", gamma), ("beta", beta),
        ("running_mean", running_mean), ("running_var", running_var),
    ):
        _check_channel_array(name, arr, c, x.device.id)

    y = cp.empty_like(x)
    x_hat = cp.empty_like(x)
    mean = cp.empty((1, c, 1, 1), dtype=cp.float32)
    var = cp.empty((1, c, 1, 1), dtype=cp.float32)
    inv_std = cp.empty((1, c, 1, 1), dtype=cp.float32)
    # Temporary arrays preserve the FP64 values between CUDA kernels.
    # CuPy's stream-aware memory pool retains/reuses buffers with stream ordering.
    mean64 = cp.empty((c,), dtype=cp.float64)
    inv64 = cp.empty((c,), dtype=cp.float64)

    arrays = (
        x, gamma, beta, running_mean, running_var,
        y, x_hat, mean, var, inv_std, mean64, inv64,
    )
    fn = _load_lib().mt_batchnorm_train_precise_f32
    rc = fn(
        *(ctypes.c_void_p(a.data.ptr) for a in arrays),
        n, c, h, w,
        ctypes.c_double(eps), ctypes.c_double(momentum),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if rc:
        try:
            message = cp.cuda.runtime.getErrorString(rc)
        except Exception:
            message = "unknown CUDA error"
        raise RuntimeError(f"Precise BatchNorm CUDA launch failed ({rc}): {message}")
    return y, x_hat, mean, var, inv_std
