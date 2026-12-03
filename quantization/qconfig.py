# mytorch/quantization/qconfig.py

from dataclasses import dataclass


@dataclass
class QConfig:
    """
    INT8 量化配置。
    """
    weight_bits: int = 8
    activation_bits: int = 8

    weight_symmetric: bool = True
    activation_symmetric: bool = True

    weight_per_channel: bool = True

    # dynamic: 每次 forward 动态统计 activation scale
    # static : 使用 calibration_table 中提前统计好的 activation scale
    activation_quant: str = "dynamic"

    activation_observer: str = "minmax"

    quantize_conv: bool = True
    quantize_linear: bool = True

    keep_first_conv_fp32: bool = False
    keep_last_linear_fp32: bool = True

    fold_bn: bool = True
    clone_model: bool = True
    verbose: bool = True