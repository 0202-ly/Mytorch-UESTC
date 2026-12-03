"""ctypes + CuPy bridge for the self-written multi-tensor CUDA Adam kernel.

Accepts one list of (weight, grad, m, v, step_size, beta1, beta2, eps, wd).
Weights/moments: CuPy FP32; gradients: CuPy FP32 or FP64; same-device C-contiguous arrays.
The entire parameter list is processed in a single CUDA launch.
"""
import ctypes
import math
import os
from pathlib import Path

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

_TILE = 256
_DESC = np.dtype([
    ('p', '<u8'), ('g', '<u8'), ('m', '<u8'), ('v', '<u8'),
    ('count', '<i8'), ('first_tile', '<i8'),
    ('step_size', '<f4'), ('beta1', '<f4'), ('beta2', '<f4'),
    ('eps', '<f4'), ('weight_decay', '<f4'), ('grad_bits', '<i4'),
], align=True)
assert _DESC.itemsize == 72, _DESC.itemsize
_LIB = None


def _get_lib():
    global _LIB
    if cp is None:
        raise RuntimeError('CuPy is required for CUDA Adam')
    if _LIB is None:
        directory = Path(__file__).resolve().parent
        libname = 'multitensor_adam.dll' if os.name == 'nt' else 'libmultitensor_adam.so'
        path = directory / libname
        if not path.exists():
            raise FileNotFoundError(f'CUDA Adam library missing: {path}; compile .cu first')
        lib = ctypes.CDLL(str(path))
        func = lib.mt_multitensor_adam_launch
        func.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_void_p]
        func.restype = ctypes.c_int
        lib.mt_multitensor_adam_descriptor_bytes.restype = ctypes.c_int
        lib.mt_multitensor_adam_tile_size.restype = ctypes.c_int
        if lib.mt_multitensor_adam_descriptor_bytes() != _DESC.itemsize:
            raise RuntimeError('CUDA Adam descriptor ABI mismatch')
        if lib.mt_multitensor_adam_tile_size() != _TILE:
            raise RuntimeError('CUDA Adam tile size mismatch')
        _LIB = lib
    return _LIB


def _check_and_pack(tensors):
    if cp is None:
        raise RuntimeError('CuPy not installed')
    if not tensors:
        return None, 0
    device_id = cp.cuda.Device().id
    intervals = []
    rows = []
    total_tiles = 0
    for j, (w, grad, m, v, step_size, b1, b2, eps, wd) in enumerate(tensors):
        arrays = (w, grad, m, v)
        for name, arr in zip(('param', 'grad', 'm', 'v'), arrays):
            if not isinstance(arr, cp.ndarray):
                raise TypeError(f'tensor #{j} {name}: must be CuPy ndarray')
            if (arr.dtype not in (cp.float32, cp.float64) if name == 'grad' else arr.dtype != cp.float32):
                raise TypeError(f'tensor #{j} {name}: FP32 weights/moments, FP32/FP64 gradients required')
            if not arr.flags.c_contiguous:
                raise ValueError(f'tensor #{j} {name}: noncontiguous in-place target is unsupported')
            if arr.shape != w.shape or arr.device.id != device_id:
                raise ValueError(f'tensor #{j} {name}: shape/device mismatch')
            if arr.size:
                intervals.append((arr.data.ptr, arr.data.ptr + arr.nbytes, j, name))
        for name, number in [('step_size', step_size), ('beta1', b1),
                             ('beta2', b2), ('eps', eps), ('weight_decay', wd)]:
            if not math.isfinite(number):
                raise ValueError(f'tensor #{j}: invalid {name}')
        if not (0 <= b1 < 1 and 0 <= b2 < 1 and eps > 0 and step_size >= 0):
            raise ValueError(f'tensor #{j}: invalid Adam hyperparameter')
        if not w.size:
            continue
        row = (int(w.data.ptr), int(grad.data.ptr), int(m.data.ptr),
               int(v.data.ptr), int(w.size), total_tiles,
               float(step_size), float(b1), float(b2), float(eps), float(wd),
               64 if grad.dtype == cp.float64 else 32)
        rows.append(row)
        total_tiles += (int(w.size) + _TILE - 1) // _TILE
    intervals.sort()
    for a, b in zip(intervals, intervals[1:]):
        if a[1] > b[0]:
            raise ValueError(f'Adam state/storage alias: tensor #{a[2]} {a[3]} '
                             f'overlaps tensor #{b[2]} {b[3]}')
    if total_tiles > 2**31 - 1:
        raise ValueError('Too many tiles for CUDA grid')
    return np.array(rows, dtype=_DESC), total_tiles


class MultiTensorAdamKernel:
    """One-launch multi-tensor Adam. Keep references through async CUDA copies."""
    def __init__(self):
        self.launch_count = 0
        self._last_descriptor = None

    def launch(self, tensors):
        host, tiles = _check_and_pack(tensors)
        if tiles == 0:
            return 0
        # Upload descriptors on the current CUDA stream, then immediately
        # launch the GPU kernel on that same stream. This upload is included
        # in end-to-end benchmarks; it is not a free operation.
        descriptor = cp.asarray(host.view(np.uint8))
        lib = _get_lib()
        rc = lib.mt_multitensor_adam_launch(
            ctypes.c_void_p(descriptor.data.ptr), int(len(host)),
            int(tiles), ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if rc:
            try:
                reason = cp.cuda.runtime.getErrorString(rc)
            except Exception:
                reason = 'unknown error'
            raise RuntimeError(f'CUDA Adam launch failed ({rc}): {reason}')
        self._last_descriptor = descriptor
        self.launch_count += 1
        return len(host)
