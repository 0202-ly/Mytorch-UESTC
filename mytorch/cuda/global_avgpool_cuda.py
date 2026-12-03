"""Self-written CUDA Global Average Pooling forward/backward + MyTorch autograd Op.

CUDA implementation supports float32/float64 CuPy NCHW arrays, positive dimensions,
output_size=(1,1) only. No CPU fallback or hidden NumPy/CuPy reduction. The C++
DLL runs on the calling CuPy current CUDA stream without device sync.

No modification to MyTorch production files is required for test-only usage.
After validation, AdaptiveAvgPool2d.forward can dispatch to GlobalAvgPool2dOp.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import cupy as cp

from ..tensor import Tensor
from ..function import Function

_DLL = Path(__file__).with_name("global_avgpool_kernels.dll")
_I32MAX = (1 << 31) - 1
_SYMBOLS = {
    cp.dtype("float32"): ("mt_gap_forward_f32", "mt_gap_backward_f32"),
    cp.dtype("float64"): ("mt_gap_forward_f64", "mt_gap_backward_f64"),
}


@lru_cache(maxsize=1)
def _load():
    if not _DLL.is_file():
        raise FileNotFoundError(
            f"CUDA GlobalAvgPool DLL not found: {_DLL}. Compile with:\n"
            r"nvcc -O3 -std=c++14 -shared mytorch\cuda\global_avgpool_kernels.cu "
            r"-o mytorch\cuda\global_avgpool_kernels.dll"
        )
    lib = ctypes.CDLL(str(_DLL))
    for names in _SYMBOLS.values():
        for name in names:
            try:
                fn = getattr(lib, name)
            except AttributeError as exc:
                raise RuntimeError(f"CUDA GlobalAvgPool DLL missing symbol {name}") from exc
            fn.argtypes = ([ctypes.c_void_p] * 2 + [ctypes.c_int] * 4 +
                           [ctypes.c_void_p])
            fn.restype = ctypes.c_int
    return lib


def _validate_input(x):
    if not isinstance(x, cp.ndarray):
        raise TypeError("CUDA GlobalAvgPool requires CuPy ndarray (GPU)")
    if x.ndim != 4:
        raise ValueError(f"Expected NCHW 4-D array, got {x.shape}")
    if x.dtype not in _SYMBOLS:
        raise TypeError(f"CUDA GlobalAvgPool accepts float32/float64, got {x.dtype}")
    dims = tuple(int(i) for i in x.shape)
    if min(dims) <= 0 or max(dims) > _I32MAX:
        raise ValueError(f"Invalid NCHW shape: {dims}")
    n, c, h, w = dims
    if n * c * h * w > _I32MAX:
        raise OverflowError("CUDA GlobalAvgPool limited to 2^31-1 elements")
    return dims


def _raise_if_cuda_error(code, symbol):
    if code:
        try:
            msg = cp.cuda.runtime.getErrorString(code)
            if isinstance(msg, bytes):
                msg = msg.decode("utf-8", "replace")
        except Exception:
            msg = f"CUDA error {code}"
        raise RuntimeError(f"{symbol} kernel launch failed: {msg}")


def global_avgpool_forward_cuda(x):
    """NCHW input -> N,C,1,1 output. Strict CUDA, float32/float64."""
    n, c, h, w = _validate_input(x)
    with cp.cuda.Device(x.device.id):
        src = cp.ascontiguousarray(x)
        out = cp.empty((n, c, 1, 1), dtype=x.dtype)
        symbol = _SYMBOLS[x.dtype][0]
        f = getattr(_load(), symbol)
        code = f(ctypes.c_void_p(src.data.ptr), ctypes.c_void_p(out.data.ptr),
                 n, c, h, w, ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        _raise_if_cuda_error(code, symbol)
        return out


def global_avgpool_backward_cuda(dy, input_shape):
    """N,C,1,1 upstream gradient -> N,C,H,W input gradient."""
    if not isinstance(dy, cp.ndarray):
        raise TypeError("CUDA GlobalAvgPool backward requires CuPy ndarray")
    if len(input_shape) != 4:
        raise ValueError(f"input_shape must be NCHW, got {input_shape!r}")
    try:
        n, c, h, w = (int(v) for v in input_shape)
    except (ValueError, TypeError) as exc:
        raise TypeError("input_shape must contain four integers") from exc
    if min(n, c, h, w) <= 0 or n * c * h * w > _I32MAX:
        raise ValueError("input_shape has invalid / oversized dimensions")
    if tuple(dy.shape) != (n, c, 1, 1):
        raise ValueError(f"dy must have shape {(n,c,1,1)}, got {dy.shape}")
    if dy.dtype not in _SYMBOLS:
        raise TypeError(f"CUDA GlobalAvgPool backward accepts float32/float64, got {dy.dtype}")
    with cp.cuda.Device(dy.device.id):
        src = cp.ascontiguousarray(dy)
        dx = cp.empty((n, c, h, w), dtype=dy.dtype)
        symbol = _SYMBOLS[dy.dtype][1]
        f = getattr(_load(), symbol)
        code = f(ctypes.c_void_p(src.data.ptr), ctypes.c_void_p(dx.data.ptr),
                 n, c, h, w, ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        _raise_if_cuda_error(code, symbol)
        return dx


class GlobalAvgPool2dOp(Function):
    """MyTorch autograd Function, compatible with Tensor.backward() topology."""

    def forward(self, x):
        if not isinstance(x, Tensor) or x.device() != "cuda":
            raise TypeError("GlobalAvgPool2dOp requires a CUDA MyTorch Tensor")
        self.x = x
        self.data = global_avgpool_forward_cuda(x.data)
        return Tensor(self.data, requires_grad=x.requires_grad, creator=self)

    def backward(self, grad=None):
        if grad is not None:
            self.grad = grad.data if isinstance(grad, Tensor) else grad
        if not self.x.requires_grad:
            return
        if self.grad is None:
            raise RuntimeError("GlobalAvgPool2dOp backward missing upstream gradient")
        if not isinstance(self.grad, cp.ndarray) or self.grad.dtype != self.x.data.dtype:
            raise TypeError("GlobalAvgPool gradient must be a CuPy ndarray with same dtype as input")
        dx = global_avgpool_backward_cuda(self.grad, self.x.shape())
        if self.x.grad is None:
            self.x.grad = self.xp.zeros_like(self.x.data)
        self.x.grad += dx

    def _get_inputs(self):
        return [self.x]
