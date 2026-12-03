"""P3 self-written MaxPool backward CUDA gather (FP32/FP64, int32/int64 argmax).

Expects exact mask layout produced/consumed by existing MyTorch MaxPool CUDA
forward and _ExtremumPoolOp.backward: (N*OH*OW,C), local indices in [0,KH*KW).
Returns full NCHW dX; no atomic ops, no hidden CPU/CuPy gradient fallback.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
import numbers

import cupy as cp

_DLL = Path(__file__).with_name("maxpool_backward_gather.dll")
_MAX32 = (1 << 31) - 1
_SYMBOLS = {
    (cp.dtype("float32"), cp.dtype("int32")): "mt_maxpool_backward_f32_i32",
    (cp.dtype("float32"), cp.dtype("int64")): "mt_maxpool_backward_f32_i64",
    (cp.dtype("float64"), cp.dtype("int32")): "mt_maxpool_backward_f64_i32",
    (cp.dtype("float64"), cp.dtype("int64")): "mt_maxpool_backward_f64_i64",
}


@lru_cache(maxsize=1)
def _load():
    if not _DLL.is_file():
        raise FileNotFoundError(
            f"Missing CUDA MaxPool backward DLL: {_DLL}\n"
            r"Compile: nvcc -O3 -std=c++14 -shared "
            r"mytorch\cuda\maxpool_backward_gather.cu -o "
            r"mytorch\cuda\maxpool_backward_gather.dll"
        )
    lib = ctypes.CDLL(str(_DLL))
    for symbol in _SYMBOLS.values():
        try:
            fn = getattr(lib, symbol)
        except AttributeError as exc:
            raise RuntimeError(f"CUDA DLL missing symbol: {symbol}") from exc
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 12 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return lib


def _pair(arg, name, minimum):
    if isinstance(arg, numbers.Integral) and not isinstance(arg, bool):
        values = (int(arg), int(arg))
    elif isinstance(arg, (tuple, list)) and len(arg) == 2:
        if any(not isinstance(v, numbers.Integral) or isinstance(v, bool) for v in arg):
            raise TypeError(f"{name} must be a pair of integers")
        values = tuple(map(int, arg))
    else:
        raise TypeError(f"{name} must be an integer or length-2 tuple")
    if any(v < minimum or v > _MAX32 for v in values):
        raise ValueError(f"{name} must be in [{minimum},{_MAX32}]")
    return values


def _int_shape(shape):
    if not isinstance(shape, (tuple, list)) or len(shape) != 4:
        raise ValueError("input_shape must be a NCHW 4-tuple")
    if any(not isinstance(v, numbers.Integral) or isinstance(v, bool) for v in shape):
        raise TypeError("input_shape must contain four integers")
    v = tuple(map(int, shape))
    if min(v) <= 0 or max(v) > _MAX32 or v[0]*v[1]*v[2]*v[3] > _MAX32:
        raise ValueError("Invalid input_shape / too many elements")
    return v


def _raise_kernel_error(code, symbol):
    if code:
        try:
            message = cp.cuda.runtime.getErrorString(code)
            if isinstance(message, bytes):
                message = message.decode("utf-8", "replace")
        except Exception:
            message = f"CUDA error {code}"
        raise RuntimeError(f"{symbol} failed: {message}")


def maxpool_backward_cuda(dy, mask, input_shape, kernel_size, stride, padding=0):
    """Return NCHW dX from NCHW dy and local argmax mask (N*OH*OW,C).

    Exact geometry/shape/dtype/device validation; continuous CUDA execution
    on the CuPy current stream. Zero-padded maxima have no real dX target.
    """
    if not isinstance(dy, cp.ndarray) or not isinstance(mask, cp.ndarray):
        raise TypeError("dy and mask must be CuPy arrays (GPU)")
    n, c, h, w = _int_shape(input_shape)
    kh, kw = _pair(kernel_size, "kernel_size", 1)
    sh, sw = _pair(stride, "stride", 1)
    ph, pw = _pair(padding, "padding", 0)
    if h + 2*ph < kh or w + 2*pw < kw:
        raise ValueError("Pooling window larger than padded input")
    oh = (h + 2*ph - kh) // sh + 1
    ow = (w + 2*pw - kw) // sw + 1
    if min(oh, ow) <= 0 or n*oh*ow*c > _MAX32 or kh*kw > _MAX32:
        raise ValueError("Invalid or oversized pooling output")
    if dy.ndim != 4 or tuple(dy.shape) != (n, c, oh, ow):
        raise ValueError(f"dy shape must be {(n,c,oh,ow)}, got {dy.shape}")
    if mask.shape != (n*oh*ow, c):
        raise ValueError(
            f"mask must have shape {(n*oh*ow,c)} with window-local argmax; "
            f"got {mask.shape}. Check existing CUDA MaxPool forward mask format."
        )
    symbol = _SYMBOLS.get((dy.dtype, mask.dtype))
    if symbol is None:
        raise TypeError(f"Only FP32/FP64 dy and int32/int64 mask are supported, got {dy.dtype}, {mask.dtype}")
    if dy.device.id != mask.device.id:
        raise ValueError("dy and mask must be on the same GPU")
    with cp.cuda.Device(dy.device.id):
        dy_c = cp.ascontiguousarray(dy)
        mask_c = cp.ascontiguousarray(mask)
        dx = cp.empty((n,c,h,w), dtype=dy.dtype)
        f = getattr(_load(), symbol)
        code = f(ctypes.c_void_p(dy_c.data.ptr), ctypes.c_void_p(mask_c.data.ptr),
                 ctypes.c_void_p(dx.data.ptr), n,c,h,w,oh,ow,kh,kw,sh,sw,ph,pw,
                 ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        _raise_kernel_error(code, symbol)
        return dx
