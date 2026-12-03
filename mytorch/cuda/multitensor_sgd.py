"""Multi-tensor SGD/zero_grad CUDA wrapper, compatible with MyTorch + CuPy.

This file does not import MyTorch or alter optimizer behavior. The parameter
list contains (CuPy weight array, CuPy gradient array, lr, weight_decay).
Weights: contiguous float32. Gradients: contiguous float32 or float64.

Descriptor allocations are cached *if and only if* pointers, shapes, dtype,
learning rate, weight decay and operation remain unchanged; no repeated H2D
copy after the first step with stable gradient buffers.
"""
import ctypes
import math
import os
from pathlib import Path

import numpy as np
import cupy as cp

_BLOCK = 256
_MAX_TILES = 2**31 - 1
_DESCR = np.dtype([
    ('param', '<u8'), ('grad', '<u8'), ('count', '<i8'), ('first_tile', '<i8'),
    ('lr', '<f8'), ('weight_decay', '<f8'), ('grad_bits', '<i4'), ('reserved', '<i4'),
], align=True)
if _DESCR.itemsize != 56:
    raise RuntimeError('Incompatible TensorDesc host layout: %d bytes' % _DESCR.itemsize)

_DLL = None


def _library():
    global _DLL
    if _DLL is None:
        directory = Path(__file__).resolve().parent
        filename = 'multitensor_sgd.dll' if os.name == 'nt' else 'libmultitensor_sgd.so'
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError('Missing CUDA library: %s\nCompile multitensor_sgd.cu first (see README).' % path)
        lib = ctypes.CDLL(str(path))
        fn = lib.mt_multitensor_sgd_launch
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p]
        fn.restype = ctypes.c_int
        lib.mt_multitensor_sgd_tile_size.restype = ctypes.c_int
        lib.mt_multitensor_sgd_descriptor_bytes.restype = ctypes.c_int
        if lib.mt_multitensor_sgd_tile_size() != _BLOCK or lib.mt_multitensor_sgd_descriptor_bytes() != _DESCR.itemsize:
            raise RuntimeError('CUDA library / Python wrapper ABI mismatch')
        _DLL = lib
    return _DLL


def _validate_pairs(pairs, zero_only):
    out = []
    dev_id = None
    memory = []
    for index, (param, grad, lr, wd) in enumerate(pairs):
        if not isinstance(param, cp.ndarray) or not isinstance(grad, cp.ndarray):
            raise TypeError('Pair %d: weight and grad must be CuPy arrays' % index)
        if param.dtype != cp.float32 or grad.dtype not in (cp.float32, cp.float64):
            raise TypeError('Pair %d: need float32 weight and float32/float64 grad' % index)
        if not param.flags.c_contiguous or not grad.flags.c_contiguous:
            raise ValueError('Pair %d: non-contiguous arrays are not supported' % index)
        if param.shape != grad.shape:
            raise ValueError('Pair %d: weight/grad shape mismatch' % index)
        if param.device.id != grad.device.id:
            raise ValueError('Pair %d: weight and grad are on different GPUs' % index)
        if dev_id is None:
            dev_id = param.device.id
        elif dev_id != param.device.id:
            raise ValueError('All tensors must be on a single GPU')
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(wd):
            raise ValueError('Invalid learning rate or weight decay')
        if not param.size:
            continue
        if param.data.ptr == grad.data.ptr:
            raise ValueError('Gradient overlaps parameter at pair %d' % index)
        # Also detect *partial* overlap, not just identical pointers.
        memory.extend([(param.data.ptr, param.data.ptr + param.nbytes, 'param', index),
                       (grad.data.ptr, grad.data.ptr + grad.nbytes, 'grad', index)])
        out.append((param, grad, float(lr), float(wd)))
    memory.sort(key=lambda x: x[0])
    for prev, nxt in zip(memory, memory[1:]):
        if prev[1] > nxt[0]:
            raise ValueError('Aliased tensors detected (%s #%d and %s #%d)' %
                             (prev[2], prev[3], nxt[2], nxt[3]))
    if dev_id is not None and cp.cuda.Device().id != dev_id:
        raise ValueError('Current CuPy device does not match tensor device')
    return out


class MultiTensorKernel:
    """Cached descriptors and async launches, bound to the calling CUDA stream.

    Use one instance per optimizer. Do not mutate/reallocate gradients while a
    kernel is running on another stream (normal single-stream training is safe).
    """
    def __init__(self):
        self._cache = {}
        self.launch_count = 0
        self.descriptor_upload_count = 0

    def launch(self, pairs, *, operation='step', clear_after_step=False,
               legacy_decay_mutates_grad=False):
        if operation not in ('step', 'zero'):
            raise ValueError('operation must be step or zero')
        if operation == 'zero' and clear_after_step:
            raise ValueError('clear_after_step only applies to step')
        data = _validate_pairs(pairs, operation == 'zero')
        if not data:
            return 0
        total_tiles = 0
        rows = []
        signature = []
        for w, g, lr, wd in data:
            tiles = (int(w.size) + _BLOCK - 1) // _BLOCK
            row = (int(w.data.ptr), int(g.data.ptr), int(w.size),
                   int(total_tiles), lr, wd, 32 if g.dtype == cp.float32 else 64, 0)
            rows.append(row)
            signature.append((w.data.ptr, g.data.ptr, w.size, lr, wd, row[6]))
            total_tiles += tiles
        if total_tiles > _MAX_TILES:
            raise ValueError('Too many tiles for single CUDA launch: %s' % total_tiles)
        key = (operation, tuple(signature))
        cached = self._cache.get(operation)
        if cached is not None and cached[0] == key:
            device_desc = cached[1]
        else:
            host_desc = np.array(rows, dtype=_DESCR)
            # Upload as bytes: avoids CuPy structured-dtype restrictions.
            device_desc = cp.asarray(host_desc.view(np.uint8))
            self._cache[operation] = (key, device_desc)
            self.descriptor_upload_count += 1
        fn = _library().mt_multitensor_sgd_launch
        rc = fn(ctypes.c_void_p(device_desc.data.ptr), len(rows), total_tiles,
                1 if operation == 'zero' else 0, int(bool(clear_after_step)),
                int(bool(legacy_decay_mutates_grad)),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if rc != 0:
            try:
                detail = cp.cuda.runtime.getErrorString(rc)
            except Exception:
                detail = 'unknown CUDA runtime error'
            raise RuntimeError('MultiTensorSGD CUDA launch error %d: %s' % (rc, detail))
        self.launch_count += 1
        return len(rows)
