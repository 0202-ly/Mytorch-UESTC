"""Minimal ctypes bridge for the first standalone MyTorch CUDA im2col experiment."""
from pathlib import Path
import ctypes
import cupy as cp

_lib = None


def _load_lib():
    global _lib
    if _lib is None:
        dll_path = Path(__file__).with_name('im2col_cuda.dll')
        if not dll_path.exists():
            raise FileNotFoundError(f'Please build CUDA DLL first: {dll_path}')
        lib = ctypes.CDLL(str(dll_path))
        func = lib.mt_im2col_nchw_f32
        func.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            *([ctypes.c_int] * 8), ctypes.c_void_p,
        ]
        func.restype = ctypes.c_int
        _lib = lib
    return _lib


def im2col_cuda(x, kernel_h, kernel_w, stride=1, padding=0):
    """Return [N*OH*OW, C*KH*KW] from NCHW contiguous FP32 CuPy input."""
    if not isinstance(x, cp.ndarray):
        raise TypeError('Expected a CuPy GPU array')
    if x.ndim != 4 or x.dtype != cp.float32 or not x.flags.c_contiguous:
        raise ValueError('Expected C-contiguous float32 CuPy array with NCHW shape')
    kernel_h, kernel_w = int(kernel_h), int(kernel_w)
    stride, padding = int(stride), int(padding)
    n, c, h, w = map(int, x.shape)
    if kernel_h <= 0 or kernel_w <= 0 or stride <= 0 or padding < 0:
        raise ValueError('kernel sizes/stride must be positive and padding nonnegative')
    oh = (h + 2 * padding - kernel_h) // stride + 1
    ow = (w + 2 * padding - kernel_w) // stride + 1
    if oh <= 0 or ow <= 0:
        raise ValueError('Kernel larger than padded image')

    out = cp.empty((n * oh * ow, c * kernel_h * kernel_w), dtype=cp.float32)
    func = _load_lib().mt_im2col_nchw_f32
    rc = func(
        ctypes.c_void_p(x.data.ptr), ctypes.c_void_p(out.data.ptr),
        n, c, h, w, kernel_h, kernel_w, stride, padding,
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr),
    )
    if rc != 0:
        raise RuntimeError(f'CUDA im2col launch failed, cudaError_t={rc}')
    return out
