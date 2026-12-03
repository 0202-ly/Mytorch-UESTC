"""Strict CuPy/ctypes bridge for fused ReLU backward (P4-B).

relu_backward_cuda(x, dy, grad_buffer=None):
    grad_buffer=None: allocate uninitialized output, kernel writes all entries.
    grad_buffer=array: kernel adds in-place, preserving residual gradient sums.

This module never falls back to a CuPy reference operation on errors.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import cupy as cp

_LIB = None
_FUNCTIONS = {}


def _library():
    global _LIB
    if _LIB is None:
        path = Path(__file__).with_name("relu_backward_fused.dll")
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing CUDA DLL: {path}. Compile relu_backward_fused.cu with nvcc first."
            )
        lib = ctypes.CDLL(str(path))
        signatures = {
            "write_f32": "mt_relu_bwd_write_f32",
            "add_f32": "mt_relu_bwd_add_f32",
            "write_f64": "mt_relu_bwd_write_f64",
            "add_f64": "mt_relu_bwd_add_f64",
        }
        for key, name in signatures.items():
            fn = getattr(lib, name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                           ctypes.c_int64, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            _FUNCTIONS[key] = fn
        _LIB = lib
    return _LIB


def relu_backward_cuda(x, dy, grad_buffer=None):
    """ReLU input grad, fusing (x>0) mask, multiplication, and accumulation.

    x,dy: same-shape same-dtype CuPy arrays, fp32/fp64, any strides.
    grad_buffer: optional existing CuPy gradient (same shape/dtype/device).
      When supplied, it is updated in-place and the identical object returned.
      Noncontiguous buffers are supported through a temporary contiguous copy.
    Inputs/outputs must not overlap in memory; typical MyTorch use satisfies it.
    """
    if not isinstance(x, cp.ndarray) or not isinstance(dy, cp.ndarray):
        raise TypeError("x and dy must be CuPy arrays; no silent CPU fallback")
    if x.shape != dy.shape:
        raise ValueError(f"ReLU backward shape mismatch: x={x.shape}, dy={dy.shape}")
    if x.dtype != dy.dtype or x.dtype not in (cp.float32, cp.float64):
        raise TypeError(f"Require matching float32/float64 x/dy, got {x.dtype}/{dy.dtype}")
    if x.device.id != dy.device.id:
        raise ValueError("x and dy must be on the same CUDA device")
    if grad_buffer is not None:
        if not isinstance(grad_buffer, cp.ndarray):
            raise TypeError("grad_buffer must be a CuPy array")
        if (grad_buffer.shape != x.shape or grad_buffer.dtype != x.dtype or
                grad_buffer.device.id != x.device.id):
            raise ValueError("grad_buffer must match input shape, dtype, and CUDA device")

    # Materialize read inputs before updating output. This also handles strides.
    x_contig = cp.ascontiguousarray(x)
    dy_contig = cp.ascontiguousarray(dy)
    adding = grad_buffer is not None
    if adding:
        out = grad_buffer if grad_buffer.flags.c_contiguous else cp.ascontiguousarray(grad_buffer)
    else:
        out = cp.empty(x.shape, dtype=x.dtype)

    if x.size == 0:
        return grad_buffer if adding else out

    # Exact data-pointer aliasing is not allowed (would corrupt ReLU saved input).
    if out.data.ptr in (x_contig.data.ptr, dy_contig.data.ptr):
        raise ValueError("grad_buffer must not alias x or dy")

    _library()
    suffix = "f32" if x.dtype == cp.float32 else "f64"
    kind = "add" if adding else "write"
    fn = _FUNCTIONS[f"{kind}_{suffix}"]
    stream = cp.cuda.get_current_stream()
    status = fn(ctypes.c_void_p(int(x_contig.data.ptr)),
                ctypes.c_void_p(int(dy_contig.data.ptr)),
                ctypes.c_void_p(int(out.data.ptr)),
                ctypes.c_int64(x.size),
                ctypes.c_void_p(int(stream.ptr)))
    if status:
        try:
            text = cp.cuda.runtime.getErrorString(status)
            if isinstance(text, bytes): text = text.decode(errors="replace")
        except Exception:
            text = "unknown CUDA runtime error"
        raise RuntimeError(f"CUDA fused ReLU backward launch failed ({status}): {text}")
    if adding and out is not grad_buffer:
        # Preserve the original gradient object when it has noncontiguous layout.
        grad_buffer[...] = out
        return grad_buffer
    return out
