"""Custom MyTorch CUDA BatchNorm2d TRAIN Backward V2 via ctypes.

Place next to batchnorm_backward_v2.cu/.dll in mytorch/cuda/.
Standalone, no modification to MyTorch's existing backward is required.
"""
import ctypes
from pathlib import Path

import cupy as cp

_LIBRARY = None
_INT_MAX = (1 << 31) - 1


def _load_library():
    global _LIBRARY
    if _LIBRARY is None:
        path = Path(__file__).with_name('batchnorm_backward_v2.dll')
        if not path.is_file():
            raise FileNotFoundError('Compile the V2 DLL first: {}'.format(path))
        dll = ctypes.CDLL(str(path))
        fn = dll.mt_batchnorm_backward_v2_f32
        # dy, xhat, gamma, inv, dx, dg, db, partial_g, partial_b, total_g, total_b
        fn.argtypes = ([ctypes.c_void_p] * 11 +
                       [ctypes.c_int] * 4 + [ctypes.c_void_p])
        fn.restype = ctypes.c_int
        for name in ('mt_bn_backward_v2_accum_bits',
                     'mt_bn_backward_v2_dx_bits',
                     'mt_bn_backward_v2_tile',
                     'mt_bn_backward_v2_fuse_max_tiles'):
            getattr(dll, name).restype = ctypes.c_int
        for name in ('mt_bn_backward_v2_small_max_m',
                     'mt_bn_backward_v2_medium_max_m'):
            getattr(dll, name).restype = ctypes.c_int
        dll.mt_bn_backward_v2_kernel_count.argtypes = [ctypes.c_int]
        dll.mt_bn_backward_v2_kernel_count.restype = ctypes.c_int
        _LIBRARY = dll
    return _LIBRARY


def compilation_info():
    """Return actual DLL compile-time options for truthful benchmark logs."""
    lib = _load_library()
    return {
        'reduction_bits': lib.mt_bn_backward_v2_accum_bits(),
        'dx_bits': lib.mt_bn_backward_v2_dx_bits(),
        'tile_elements': lib.mt_bn_backward_v2_tile(),
        'fusion_limit_tiles': lib.mt_bn_backward_v2_fuse_max_tiles(),
        'small_max_m': lib.mt_bn_backward_v2_small_max_m(),
        'medium_max_m': lib.mt_bn_backward_v2_medium_max_m(),
    }


def kernel_plan(n, h, w):
    """Return the ACTUAL launch plan of the compiled DLL for this N,H,W."""
    m = int(n) * int(h) * int(w)
    if m < 1 or m > _INT_MAX:
        raise ValueError('invalid M')
    cfg = compilation_info()
    kind = ('small-warp' if m <= 32 else
            'small-fused' if m <= cfg['small_max_m'] else
            'medium-reduce-dx' if m <= cfg['medium_max_m'] else
            'tiled-reduce-dx')
    tiles = (m + cfg['tile_elements'] - 1) // cfg['tile_elements']
    return {'path': kind, 'kernels': int(_load_library().mt_bn_backward_v2_kernel_count(m)),
            'tiles': tiles if kind == 'tiled-reduce-dx' else 0}


def _check(name, arr, dev):
    if not isinstance(arr, cp.ndarray):
        raise TypeError('{} must be a CuPy array'.format(name))
    if arr.dtype != cp.float32:
        raise TypeError('{} must be float32, got {}'.format(name, arr.dtype))
    if arr.device.id != dev:
        raise ValueError('{} is not on the same CUDA device'.format(name))


def batchnorm_backward_train_cuda_v2(dy, x_hat, gamma, inv_std):
    """Return (dx[N,C,H,W], dgamma[1,C,1,1], dbeta[1,C,1,1]).

    Inputs: CuPy FP32 NCHW dy/x_hat, gamma/inv_std shape (C,) or (1,C,1,1).
    Output arrays are newly allocated; caller must accumulate Tensor.grad.
    Uses CuPy's CURRENT stream and does not synchronize.
    """
    if not isinstance(dy, cp.ndarray) or dy.ndim != 4:
        raise TypeError('dy must be a 4D CuPy array')
    n, c, h, w = (int(v) for v in dy.shape)
    if min(n, c, h, w) <= 0 or max(n, c, h, w) > _INT_MAX:
        raise ValueError('invalid NCHW shape')
    if h * w > _INT_MAX or n * h * w > _INT_MAX:
        raise ValueError('too many elements per channel')
    if x_hat.shape != dy.shape:
        raise ValueError('x_hat shape must exactly match dy')
    dev = dy.device.id
    for name, arr in (('dy', dy), ('x_hat', x_hat),
                      ('gamma', gamma), ('inv_std', inv_std)):
        _check(name, arr, dev)
    for name, arr in (('gamma', gamma), ('inv_std', inv_std)):
        if arr.shape not in ((c,), (1, c, 1, 1)):
            raise ValueError('{} shape must be (C,) or (1,C,1,1)'.format(name))

    info = compilation_info()
    tile = info['tile_elements']
    k = (n * h * w + tile - 1) // tile
    total = n * c * h * w
    if c * k > _INT_MAX or (total - 1) // 256 + 1 > _INT_MAX:
        raise ValueError('CUDA grid exceeds 32-bit launch limit')

    dy_c = cp.ascontiguousarray(dy)
    hat_c = cp.ascontiguousarray(x_hat)
    gamma_c = cp.ascontiguousarray(gamma)
    inv_c = cp.ascontiguousarray(inv_std)

    dx = cp.empty_like(dy_c)
    dgamma = cp.empty((1, c, 1, 1), dtype=cp.float32)
    dbeta = cp.empty((1, c, 1, 1), dtype=cp.float32)
    # Small path is fully fused: avoid unnecessary scratch allocations.
    # Medium path needs just one double total per channel.
    # Tiled path needs (C, K) double partials.
    if n * h * w <= info['small_max_m']:
        partial_g = None
        partial_b = None
    elif n * h * w <= info['medium_max_m']:
        partial_g = cp.empty((c,), dtype=cp.float64)
        partial_b = cp.empty((c,), dtype=cp.float64)
    else:
        partial_g = cp.empty((c, k), dtype=cp.float64)
        partial_b = cp.empty((c, k), dtype=cp.float64)
    if n * h * w > info['medium_max_m'] and k > info['fusion_limit_tiles']:
        total_g = cp.empty((c,), dtype=cp.float64)
        total_b = cp.empty((c,), dtype=cp.float64)
        total_g_ptr = ctypes.c_void_p(total_g.data.ptr)
        total_b_ptr = ctypes.c_void_p(total_b.data.ptr)
    else:
        total_g_ptr = ctypes.c_void_p(0)
        total_b_ptr = ctypes.c_void_p(0)
        total_g = None
        total_b = None

    # Keep all temporaries alive through DLL launch. CUDA runs asynchronously:
    # CuPy's default memory pool retains allocations until the stream has
    # finished, and current-stream ordering keeps scratch valid for both kernels.
    inputs = (dy_c, hat_c, gamma_c, inv_c, dx, dgamma, dbeta, partial_g, partial_b)

    def gpu_ptr(a):
        return ctypes.c_void_p(a.data.ptr) if a is not None else ctypes.c_void_p(0)
    fn = _load_library().mt_batchnorm_backward_v2_f32
    rc = fn(
        *(gpu_ptr(a) for a in inputs),
        total_g_ptr, total_b_ptr,
        n, c, h, w,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if rc:
        try:
            details = cp.cuda.runtime.getErrorString(rc)
        except Exception:
            details = 'unknown launch error'
        raise RuntimeError('BatchNorm Backward V2 CUDA error {}: {}'.format(rc, details))
    return dx, dgamma, dbeta
