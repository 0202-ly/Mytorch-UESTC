"""Standalone CUDA C++ BatchNorm2d *training backward* via ctypes.

Place next to mytorch/cuda/batchnorm_backward_cuda.dll. Requires CuPy and
float32 NCHW. Complements (does not replace) batchnorm_train_cuda forward.
"""
import ctypes
from pathlib import Path

import cupy as cp

_LIB = None
_INT_MAX = (1 << 31) - 1


def _load_lib():
    global _LIB
    if _LIB is None:
        path = Path(__file__).with_name('batchnorm_backward_cuda.dll')
        if not path.is_file():
            raise FileNotFoundError(
                'Compile batchnorm_backward_cuda.cu before use: {}'.format(path)
            )
        lib = ctypes.CDLL(str(path))
        fn = lib.mt_batchnorm_backward_train_f32
        fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        fn.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _check_array(name, arr, device_id):
    if not isinstance(arr, cp.ndarray):
        raise TypeError('{} must be a CuPy GPU array'.format(name))
    if arr.dtype != cp.float32:
        raise ValueError('{} must be float32, got {}'.format(name, arr.dtype))
    if arr.device.id != device_id:
        raise ValueError('{} is on a different GPU'.format(name))


def batchnorm_backward_train_cuda(dy, x_hat, gamma, inv_std):
    """Compute BN train-mode gradients. No model state is modified.

    dy, x_hat: [N,C,H,W] CuPy FP32
    gamma, inv_std: [C] or [1,C,1,1] CuPy FP32
    returns: dx [N,C,H,W], dgamma [1,C,1,1], dbeta [1,C,1,1]

    All outputs are new allocations. MyTorch must accumulate them with +=
    when multiple autograd paths write to the same Tensor.grad.
    Kernel launches enqueue on CuPy's current stream; no device sync here.
    """
    if not isinstance(dy, cp.ndarray) or dy.ndim != 4:
        raise TypeError('dy must be a 4D CuPy NCHW array')
    n, c, h, w = map(int, dy.shape)
    if min(n, c, h, w) <= 0 or max(n, c, h, w) > _INT_MAX:
        raise ValueError('Invalid shape')
    if h * w > _INT_MAX or n * h * w > _INT_MAX:
        raise ValueError('Too many elements per channel')
    if (n * c * h * w + 255) // 256 > _INT_MAX:
        raise ValueError('1D launch grid is too large')

    for name, arr in (('dy', dy), ('x_hat', x_hat),
                      ('gamma', gamma), ('inv_std', inv_std)):
        _check_array(name, arr, dy.device.id)

    if x_hat.shape != dy.shape:
        raise ValueError('x_hat must match dy NCHW shape')
    for name, arr in (('gamma', gamma), ('inv_std', inv_std)):
        if arr.shape not in ((c,), (1, c, 1, 1)):
            raise ValueError('{} shape must be (C,) or (1,C,1,1)'.format(name))

    # Allow noncontiguous upstream gradients, but explicitly make them contiguous.
    dy_contig = cp.ascontiguousarray(dy)
    hat_contig = cp.ascontiguousarray(x_hat)
    gamma_contig = cp.ascontiguousarray(gamma)
    inv_contig = cp.ascontiguousarray(inv_std)

    dx = cp.empty_like(dy_contig)
    dgamma = cp.empty((1, c, 1, 1), dtype=cp.float32)
    dbeta = cp.empty((1, c, 1, 1), dtype=cp.float32)

    ptrs = [dy_contig, hat_contig, gamma_contig, inv_contig, dx, dgamma, dbeta]
    rc = _load_lib().mt_batchnorm_backward_train_f32(
        *(ctypes.c_void_p(a.data.ptr) for a in ptrs),
        n, c, h, w,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if rc != 0:
        try:
            msg = cp.cuda.runtime.getErrorString(rc)
        except Exception:
            msg = '(unknown CUDA launch error)'
        raise RuntimeError('CUDA BN backward launch failed: {} {}'.format(rc, msg))

    return dx, dgamma, dbeta
