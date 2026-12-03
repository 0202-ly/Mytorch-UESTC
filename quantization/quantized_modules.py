# mytorch/quantization/quantized_modules.py

import numpy as np

from mytorch.tensor import Tensor
from mytorch.modules import Module, Linear, Conv2d

from .qparams import symmetric_quant_params
from .functional import (
    to_numpy,
    quantize_tensor,
    dynamic_quantize_activation,
    im2col_nchw,
)

def _quantize_activation(x_np, activation_scale=None):
    """
    静态 / 动态激活量化统一入口。

    activation_scale is None:
        动态量化，每次 forward 现场计算 scale。

    activation_scale is not None:
        静态 PTQ，使用 calibration_table 中固定的 scale。
    """
    if activation_scale is None:
        return dynamic_quantize_activation(x_np)

    x_scale = float(activation_scale)
    qx = quantize_tensor(x_np, x_scale)
    return qx, x_scale

class QuantizedLinear(Module):
    """
    Linear 的 INT8 推理版本。

    支持两种模式：
    1. 动态激活量化：activation_scale=None
    2. 静态 PTQ：activation_scale 来自 calibration_table
    """

    def __init__(
        self,
        float_linear: Linear,
        per_channel=True,
        activation_scale=None,
        layer_name=None,
    ):
        super().__init__()

        self.training = False
        self.per_channel = per_channel
        self.activation_scale = activation_scale
        self.layer_name = layer_name

        weight = to_numpy(float_linear.weight).astype(np.float32)

        if per_channel:
            # Linear weight: [in_features, out_features]
            qparams = symmetric_quant_params(
                weight,
                axis=0,
                keepdims=True,
            )
        else:
            qparams = symmetric_quant_params(weight)

        self.qweight = quantize_tensor(weight, qparams.scale)
        self.weight_scale = qparams.scale.astype(np.float32)

        if float_linear.bias is not None:
            self.bias = to_numpy(float_linear.bias).astype(np.float32)
        else:
            self.bias = None

        self.in_features = weight.shape[0]
        self.out_features = weight.shape[1]

    def forward(self, x):
        x_np = to_numpy(x).astype(np.float32)

        qx, x_scale = _quantize_activation(
            x_np,
            activation_scale=self.activation_scale,
        )

        acc = qx.astype(np.int32) @ self.qweight.astype(np.int32)

        if self.per_channel:
            y = acc.astype(np.float32) * (
                x_scale * self.weight_scale.reshape(1, -1)
            )
        else:
            y = acc.astype(np.float32) * (
                x_scale * float(self.weight_scale)
            )

        if self.bias is not None:
            y = y + self.bias

        return Tensor(y.astype(np.float32), requires_grad=False)
    
class QuantizedConv2d(Module):
    """
    Conv2d 的 INT8 推理版本。

    支持两种模式：
    1. 动态激活量化：activation_scale=None
    2. 静态 PTQ：activation_scale 来自 calibration_table
    """

    def __init__(
        self,
        float_conv: Conv2d,
        per_channel=True,
        activation_scale=None,
        layer_name=None,
    ):
        super().__init__()

        self.training = False
        self.per_channel = per_channel
        self.activation_scale = activation_scale
        self.layer_name = layer_name

        self.in_channels = float_conv.in_channels
        self.out_channels = float_conv.out_channels
        self.kernel_size = float_conv.kernel_size
        self.stride = float_conv.stride
        self.padding = float_conv.padding
        self.dilation = float_conv.dilation
        self.groups = float_conv.groups

        weight = to_numpy(float_conv.weight).astype(np.float32)

        if per_channel:
            # Conv weight: [out_channels, in_channels // groups, kh, kw]
            qparams = symmetric_quant_params(
                weight,
                axis=(1, 2, 3),
                keepdims=True,
            )
        else:
            qparams = symmetric_quant_params(weight)

        self.qweight = quantize_tensor(weight, qparams.scale)
        self.weight_scale = qparams.scale.astype(np.float32)

        if float_conv.bias is not None:
            self.bias = to_numpy(float_conv.bias).reshape(-1).astype(np.float32)
        else:
            self.bias = None

    def forward(self, x):
        x_np = to_numpy(x).astype(np.float32)

        n, c, h, w = x_np.shape

        qx, x_scale = _quantize_activation(
            x_np,
            activation_scale=self.activation_scale,
        )

        col, out_h, out_w = im2col_nchw(
            qx,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
        )

        kh, kw = self.kernel_size
        groups = self.groups

        out_channels = self.out_channels
        out_per_group = out_channels // groups
        in_per_group = c // groups
        k_per_group = in_per_group * kh * kw

        col_grouped = col.reshape(-1, groups, k_per_group)

        qweight_grouped = self.qweight.reshape(
            groups,
            out_per_group,
            k_per_group,
        )

        out_flat = np.zeros(
            (col.shape[0], out_channels),
            dtype=np.float32,
        )

        for g in range(groups):
            acc = (
                col_grouped[:, g, :].astype(np.int32)
                @ qweight_grouped[g].T.astype(np.int32)
            )

            start = g * out_per_group
            end = start + out_per_group

            if self.per_channel:
                w_scale = self.weight_scale.reshape(-1)[start:end]
                out_flat[:, start:end] = acc.astype(np.float32) * (
                    x_scale * w_scale.reshape(1, -1)
                )
            else:
                out_flat[:, start:end] = acc.astype(np.float32) * (
                    x_scale * float(self.weight_scale)
                )

        if self.bias is not None:
            out_flat += self.bias.reshape(1, -1)

        out = out_flat.reshape(n, out_h, out_w, out_channels)
        out = out.transpose(0, 3, 1, 2)

        return Tensor(out.astype(np.float32), requires_grad=False)