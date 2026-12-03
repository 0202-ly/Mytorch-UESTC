# mytorch/quantization/functional.py

import numpy as np


INT8_MIN = -127
INT8_MAX = 127


def to_numpy(x):
    """
    Tensor / numpy / cupy -> numpy
    """
    if hasattr(x, "data"):
        x = x.data

    if hasattr(x, "get"):
        x = x.get()

    return np.asarray(x)


def quantize_tensor(x, scale):
    """
    FP32 -> INT8
    """
    q = np.round(x / scale)
    q = np.clip(q, INT8_MIN, INT8_MAX)
    return q.astype(np.int8)


def dequantize_tensor(q, scale):
    """
    INT8 -> FP32
    """
    return q.astype(np.float32) * scale


def dynamic_quantize_activation(x, num_bits=8):
    """
    推理时动态量化激活。
    """
    x = to_numpy(x).astype(np.float32)

    qmax = 2 ** (num_bits - 1) - 1
    scale = max(float(np.max(np.abs(x))) / qmax, 1e-8)

    q = quantize_tensor(x, scale)
    return q, scale


def int8_linear_forward(x_fp32, qweight, x_scale, w_scale, bias=None):
    """
    INT8 Linear:
        int8 x int8 -> int32 -> fp32
    """
    acc = x_fp32.astype(np.int32) @ qweight.astype(np.int32)

    y = acc.astype(np.float32) * (x_scale * w_scale)

    if bias is not None:
        y = y + bias

    return y.astype(np.float32)


def im2col_nchw(x, kernel_size, stride, padding, dilation):
    """
    NCHW im2col，用于 INT8 Conv2d。
    """
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation

    n, c, h, w = x.shape

    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1

    out_h = (h + 2 * ph - eff_kh) // sh + 1
    out_w = (w + 2 * pw - eff_kw) // sw + 1

    x_pad = np.pad(
        x,
        ((0, 0), (0, 0), (ph, ph), (pw, pw)),
        mode="constant",
    )

    col = np.zeros(
        (n, c, kh, kw, out_h, out_w),
        dtype=x.dtype,
    )

    for ky in range(kh):
        y_start = ky * dh
        y_end = y_start + sh * out_h

        for kx in range(kw):
            x_start = kx * dw
            x_end = x_start + sw * out_w

            col[:, :, ky, kx, :, :] = x_pad[
                :,
                :,
                y_start:y_end:sh,
                x_start:x_end:sw,
            ]

    col = col.transpose(0, 4, 5, 1, 2, 3)
    col = col.reshape(n * out_h * out_w, c * kh * kw)

    return col, out_h, out_w