"""Standalone ctypes wrapper for MyTorch's CUDA BatchNorm2d train forward.

Install at mytorch/cuda/batchnorm_cuda.py, beside batchnorm_cuda.dll.
Only float32, contiguous NCHW, affine=True, training=True are supported.
The existing MyTorch BatchNorm2dOp.backward can use x_hat and inv_std.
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
        path = Path(__file__).with_name('batchnorm_cuda.dll')
        if not path.is_file():
            raise FileNotFoundError(
                f'CUDA DLL not found: {path}; compile batchnorm_cuda.cu first'
            )
        lib = ctypes.CDLL(str(path))
        fn = lib.mt_batchnorm_train_f32
        fn.argtypes = (
            [ctypes.c_void_p] * 10  # x,gamma,beta,run_mean,run_var,y,x_hat,mean,var,inv_std
            + [ctypes.c_int] * 4    # N,C,H,W
            + [ctypes.c_float] * 2  # eps,momentum
            + [ctypes.c_void_p]     # CUDA stream
        )
        fn.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _check_channel_array(name, a, c, device_id):
    if not isinstance(a, cp.ndarray):
        raise TypeError(f'{name} must be a CuPy array')
    if a.dtype != cp.float32 or not a.flags.c_contiguous:
        raise ValueError(f'{name} must be contiguous float32')
    if a.shape not in ((c,), (1, c, 1, 1)):
        raise ValueError(f'{name} shape must be (C,) or (1,C,1,1), got {a.shape}')
    if a.device.id != device_id:
        raise ValueError(f'{name} is on a different CUDA device')


def batchnorm_train_cuda(x, gamma, beta, running_mean, running_var,
                         *, eps=1e-5, momentum=0.1):
    """Perform BatchNorm2d train forward on CuPy GPU arrays.

    Returns: y, x_hat, batch_mean, batch_var, inv_std
      y/x_hat: NCHW float32
      batch_mean/batch_var/inv_std: (1,C,1,1) float32

    Important: running_mean and running_var are mutated IN PLACE.
    The operation is enqueued on CuPy's current CUDA stream (no sync).
    This is a training-only forward; no autograd is invoked here.
    """
    if not isinstance(x, cp.ndarray):
        raise TypeError('x must be a CuPy GPU array')
    if x.ndim != 4 or x.dtype != cp.float32 or not x.flags.c_contiguous:
        raise ValueError('x must be contiguous float32 with NCHW shape')

    n, c, h, w = map(int, x.shape)
    if min(n, c, h, w) <= 0 or h * w > _INT32_MAX or n * h * w > _INT32_MAX:
        raise ValueError('NCHW dimensions invalid or channel reduction too large')
    if max(n, c, h, w) > _INT32_MAX:
        raise ValueError('CUDA ABI supports only int32 dimension arguments')
    if (n * c * h * w + 255) // 256 > _INT32_MAX:
        raise ValueError('Output too large for 1D CUDA grid')
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError('eps must be finite and > 0')
    if not (math.isfinite(momentum) and 0 <= momentum <= 1):
        raise ValueError('momentum must be finite and between 0 and 1')

    for name, arr in (
        ('gamma', gamma), ('beta', beta),
        ('running_mean', running_mean), ('running_var', running_var)
    ):
        _check_channel_array(name, arr, c, x.device.id)

    # These buffers match BatchNorm2dOp's cache and broadcast shapes.
    y = cp.empty_like(x)
    x_hat = cp.empty_like(x)
    batch_mean = cp.empty((1, c, 1, 1), dtype=cp.float32)
    batch_var = cp.empty((1, c, 1, 1), dtype=cp.float32)
    inv_std = cp.empty((1, c, 1, 1), dtype=cp.float32)

    args = [
        x, gamma, beta, running_mean, running_var,
        y, x_hat, batch_mean, batch_var, inv_std,
    ]
    fn = _load_lib().mt_batchnorm_train_f32
    result = fn(
        *(ctypes.c_void_p(a.data.ptr) for a in args),
        n, c, h, w,
        ctypes.c_float(eps), ctypes.c_float(momentum),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if result != 0:
        try:
            desc = cp.cuda.runtime.getErrorString(result)
        except Exception:
            desc = '(CUDA error)'
        raise RuntimeError(f'BatchNorm CUDA launch failed: {result} {desc}')

    return y, x_hat, batch_mean, batch_var, inv_std
