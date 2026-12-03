"""MyTorch FP32 fused Softmax + CrossEntropy CUDA C++ wrapper.

Forward: (N,C) float32 logits + integer labels -> scalar float32 MEAN loss.
Backward: optional in-place accumulation into float32/float64 gradient buffers.
No CPU sync on the default fast path. Strict index validation is opt-in.
"""
import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

import cupy as cp

_LIB = None
_MAX_INT32 = 2**31 - 1


@dataclass
class CrossEntropyCache:
    row_losses: cp.ndarray
    row_max: cp.ndarray
    row_inv_sum: cp.ndarray
    logits_ref: cp.ndarray
    target_ref: cp.ndarray
    loss: cp.ndarray


def _get_lib():
    global _LIB
    if _LIB is None:
        name = ('softmax_cross_entropy_cuda.dll' if os.name == 'nt'
                else 'libsoftmax_cross_entropy_cuda.so')
        path = Path(__file__).resolve().parent / name
        if not path.is_file():
            raise FileNotFoundError(
                'Missing %s. Compile softmax_cross_entropy_cuda.cu with nvcc first.' % path)
        lib = ctypes.CDLL(str(path))
        forward = lib.mt_softmax_ce_forward_f32
        forward.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p])
        forward.restype = ctypes.c_int
        backward = lib.mt_softmax_ce_backward_f32
        backward.argtypes = ([ctypes.c_void_p] * 6 + [ctypes.c_int] * 6 + [ctypes.c_void_p])
        backward.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _check_logits_labels(logits, targets):
    if not isinstance(logits, cp.ndarray) or logits.ndim != 2 or logits.dtype != cp.float32:
        raise TypeError('logits must be a 2D CuPy float32 array')
    if not logits.flags.c_contiguous:
        raise ValueError('logits must be C-contiguous; call cp.ascontiguousarray first')
    n, c = logits.shape
    if n < 1 or c < 1 or n > _MAX_INT32 or c > _MAX_INT32:
        raise ValueError('N and C must lie in [1, 2**31-1]')
    if not isinstance(targets, cp.ndarray) or targets.dtype not in (cp.int32, cp.int64):
        raise TypeError('targets must be CuPy int32 or int64 class indices')
    if targets.shape not in ((n,), (n, 1)):
        raise ValueError('target shape must be (N,) or (N,1)')
    targets = targets.reshape(-1)
    if not targets.flags.c_contiguous:
        raise ValueError('targets must be C-contiguous')
    if targets.device.id != logits.device.id or cp.cuda.Device().id != logits.device.id:
        raise ValueError('all arrays and current CUDA device must match')
    return targets, n, c


def _raise_cuda_error(code, name):
    if code:
        try:
            msg = cp.cuda.runtime.getErrorString(code)
        except Exception:
            msg = 'unknown CUDA error'
        raise RuntimeError('%s launch error %d: %s' % (name, code, msg))


def _ptr(a):
    return ctypes.c_void_p(a.data.ptr)


def forward_cuda(logits, targets, *, validate_targets=False):
    """Return (scalar_loss: CuPy FP32, cache: CrossEntropyCache).

    Fast mode: if a label is out of range, returns NaN loss (never reads OOB).
    Set validate_targets=True for an explicit ValueError; this adds GPU sync.
    """
    target, n, c = _check_logits_labels(logits, targets)
    if validate_targets:
        if bool(cp.any((target < 0) | (target >= c)).item()):
            raise ValueError('class label out of range [0, %d)' % c)
    row_losses = cp.empty((n,), dtype=cp.float32)
    row_max = cp.empty((n,), dtype=cp.float32)
    row_inv_sum = cp.empty((n,), dtype=cp.float32)
    loss = cp.empty((), dtype=cp.float32)
    rc = _get_lib().mt_softmax_ce_forward_f32(
        _ptr(logits), _ptr(target), _ptr(row_losses), _ptr(row_max),
        _ptr(row_inv_sum), _ptr(loss),
        n, c, 32 if target.dtype == cp.int32 else 64,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    _raise_cuda_error(rc, 'SoftmaxCE forward')
    return loss, CrossEntropyCache(row_losses, row_max, row_inv_sum,
                                   logits, target, loss)


def backward_cuda(logits, targets, cache, grad_logits,
                  *, upstream=None, accumulate=True):
    """Write d(logits) to grad_logits, accumulating if requested.

    CUDA backward uses saved (row_max, row_inv_sum), without a (N,C) softmax
    cache. grad_logits may be float32 or float64, matching MyTorch autograd.
    upstream: GPU float32/float64 scalar; None means scalar one on GPU.
    """
    target, n, c = _check_logits_labels(logits, targets)
    if not isinstance(cache, CrossEntropyCache):
        raise TypeError('cache must be from forward_cuda')
    if (cache.logits_ref is not logits or cache.target_ref.data.ptr != target.data.ptr
            or cache.logits_ref.shape != logits.shape):
        raise ValueError('cache does not belong to the supplied logits / targets')
    if not isinstance(grad_logits, cp.ndarray):
        raise TypeError('grad_logits must be CuPy array')
    if (grad_logits.shape != logits.shape or grad_logits.dtype not in (cp.float32, cp.float64)
            or not grad_logits.flags.c_contiguous or grad_logits.device.id != logits.device.id):
        raise ValueError('grad_logits must be contiguous float32/float64, same shape/device')
    if grad_logits.data.ptr == logits.data.ptr:
        raise ValueError('grad_logits must not alias logits')
    if upstream is None:
        upstream = _default_upstream(logits.device.id)
    if (not isinstance(upstream, cp.ndarray) or upstream.size != 1
            or upstream.dtype not in (cp.float32, cp.float64)
            or not upstream.flags.c_contiguous or upstream.device.id != logits.device.id):
        raise ValueError('upstream must be a 1-element CuPy float32/float64 scalar')
    rc = _get_lib().mt_softmax_ce_backward_f32(
        _ptr(logits), _ptr(target), _ptr(cache.row_max), _ptr(cache.row_inv_sum),
        _ptr(upstream), _ptr(grad_logits),
        n, c, 32 if target.dtype == cp.int32 else 64,
        32 if upstream.dtype == cp.float32 else 64,
        32 if grad_logits.dtype == cp.float32 else 64,
        int(bool(accumulate)), ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    _raise_cuda_error(rc, 'SoftmaxCE backward')
    return grad_logits


_UPSTREAM_BY_DEVICE = {}


def _default_upstream(device_id):
    if device_id not in _UPSTREAM_BY_DEVICE:
        _UPSTREAM_BY_DEVICE[device_id] = cp.asarray(1.0, dtype=cp.float32)
    return _UPSTREAM_BY_DEVICE[device_id]
