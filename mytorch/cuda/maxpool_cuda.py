"""ctypes bridge for MyTorch CUDA Fused MaxPool2d forward (FP32 NCHW)."""
import ctypes
from pathlib import Path

import cupy as cp

_lib = None


def _pair(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"{name} must be int or length-2 pair")
        result = int(value[0]), int(value[1])
    else:
        result = int(value), int(value)
    return result


def _load_lib():
    global _lib
    if _lib is None:
        path = Path(__file__).with_name("maxpool_cuda.dll")
        if not path.exists():
            raise FileNotFoundError(f"Compile maxpool_cuda.cu first: {path}")
        lib = ctypes.CDLL(str(path))
        fn = lib.mt_maxpool_nchw_f32
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            *([ctypes.c_int] * 10),
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        _lib = lib
    return _lib


def maxpool_cuda(x, kernel_size, stride=None, padding=0):
    """Return (y, mask) where y is NCHW FP32 and mask is [N*OH*OW,C] int64.

    Assumes input is contiguous, 4-D, float32 CuPy GPU array.
    Matches MyTorch _im2col_ext's ZERO padding and first-argmax semantics.
    """
    if not isinstance(x, cp.ndarray):
        raise TypeError("x must be a CuPy GPU array")
    if x.ndim != 4 or x.dtype != cp.float32 or not x.flags.c_contiguous:
        raise ValueError("x must be a C-contiguous float32 NCHW CuPy array")

    kh, kw = _pair(kernel_size, "kernel_size")
    sh, sw = _pair(kernel_size if stride is None else stride, "stride")
    ph, pw = _pair(padding, "padding")
    n, c, h, w = map(int, x.shape)
    if min(n, c, h, w, kh, kw, sh, sw) <= 0 or ph < 0 or pw < 0:
        raise ValueError("positive dimensions/kernel/stride and nonnegative padding required")
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    if oh <= 0 or ow <= 0:
        raise ValueError("kernel larger than padded input")
    params = (n, c, h, w, kh, kw, sh, sw, ph, pw)
    if any(v > 2147483647 for v in params):
        raise ValueError("dimensions/parameters exceed 32-bit CUDA ABI")
    if n * c * oh * ow > 2147483647 * 256:
        raise ValueError("output too large for 1-D grid")

    y = cp.empty((n, c, oh, ow), dtype=cp.float32)
    mask = cp.empty((n * oh * ow, c), dtype=cp.int64)
    fn = _load_lib().mt_maxpool_nchw_f32
    rc = fn(
        ctypes.c_void_p(x.data.ptr),
        ctypes.c_void_p(y.data.ptr),
        ctypes.c_void_p(mask.data.ptr),
        *params,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if rc != 0:
        raise RuntimeError(f"CUDA MaxPool launch failed; cudaError_t={rc}")
    return y, mask
