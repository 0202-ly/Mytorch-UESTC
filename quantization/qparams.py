# mytorch/quantization/qparams.py

import numpy as np
from dataclasses import dataclass


@dataclass
class QuantParams:
    scale: np.ndarray
    zero_point: np.ndarray = None
    dtype: str = "int8"


def symmetric_quant_params(x, num_bits=8, axis=None, keepdims=False, eps=1e-8):
    """
    对称量化:
        scale = max(abs(x)) / qmax
        zero_point = 0
    """
    qmax = 2 ** (num_bits - 1) - 1
    max_abs = np.max(np.abs(x), axis=axis, keepdims=keepdims)
    scale = np.maximum(max_abs / qmax, eps).astype(np.float32)

    zero_point = np.zeros_like(scale, dtype=np.int32)

    return QuantParams(
        scale=scale,
        zero_point=zero_point,
        dtype="int8",
    )