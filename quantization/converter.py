# mytorch/quantization/converter.py

import copy

from mytorch.modules import Module, Conv2d, Linear
from mytorch.constant_folding import fold_dynamic_fused_conv_bn_for_inference_

from .qconfig import QConfig
from .quantized_modules import QuantizedConv2d, QuantizedLinear


def _count_layers(module, layer_type):
    count = 0

    def visit(obj):
        nonlocal count

        if isinstance(obj, layer_type):
            count += 1
            return

        if isinstance(obj, Module):
            for value in obj.__dict__.values():
                visit(value)

        elif isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)

        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)

    visit(module)
    return count


def _get_activation_scale(layer_name, qconfig, calibration_table):
    """
    根据 layer_name 从 calibration_table 里取 activation scale。

    dynamic:
        返回 None，量化层 forward 时动态计算 scale。

    static:
        必须从 calibration_table 中找到对应层的 scale。
    """
    if qconfig.activation_quant == "dynamic":
        return None

    if qconfig.activation_quant != "static":
        raise ValueError(
            f"Unsupported activation_quant={qconfig.activation_quant}, "
            "expected 'dynamic' or 'static'."
        )

    if calibration_table is None:
        raise ValueError(
            "Static PTQ requires calibration_table, "
            "but calibration_table is None."
        )

    if layer_name not in calibration_table:
        raise KeyError(
            f"Layer '{layer_name}' not found in calibration_table. "
            "请确认 calibrate_model() 和 quantize_model() 使用的是同一个模型结构，"
            "并且 calibrate_model(..., observe='input')。"
        )

    return float(calibration_table[layer_name]["scale"])


def _replace_value(layer_name, value, qconfig, state, calibration_table):
    """
    递归替换单个 value。
    layer_name 必须和 calibration.py 生成的名字保持一致。
    """

    if isinstance(value, Conv2d):
        state["conv_seen"] += 1

        if qconfig.keep_first_conv_fp32 and state["conv_seen"] == 1:
            value.eval()
            return value

        if qconfig.quantize_conv:
            activation_scale = _get_activation_scale(
                layer_name,
                qconfig,
                calibration_table,
            )

            return QuantizedConv2d(
                value,
                per_channel=qconfig.weight_per_channel,
                activation_scale=activation_scale,
                layer_name=layer_name,
            )

        return value

    if isinstance(value, Linear):
        state["linear_seen"] += 1

        if (
            qconfig.keep_last_linear_fp32
            and state["linear_seen"] == state["linear_total"]
        ):
            value.eval()
            return value

        if qconfig.quantize_linear:
            activation_scale = _get_activation_scale(
                layer_name,
                qconfig,
                calibration_table,
            )

            return QuantizedLinear(
                value,
                per_channel=qconfig.weight_per_channel,
                activation_scale=activation_scale,
                layer_name=layer_name,
            )

        return value

    if isinstance(value, Module):
        _convert_module_inplace(
            value,
            prefix=layer_name,
            qconfig=qconfig,
            state=state,
            calibration_table=calibration_table,
        )
        return value

    if isinstance(value, list):
        new_items = []
        for idx, item in enumerate(value):
            child_name = f"{layer_name}.{idx}"
            new_items.append(
                _replace_value(
                    child_name,
                    item,
                    qconfig,
                    state,
                    calibration_table,
                )
            )
        return new_items

    if isinstance(value, tuple):
        new_items = []
        for idx, item in enumerate(value):
            child_name = f"{layer_name}.{idx}"
            new_items.append(
                _replace_value(
                    child_name,
                    item,
                    qconfig,
                    state,
                    calibration_table,
                )
            )
        return tuple(new_items)

    if isinstance(value, dict):
        new_dict = {}
        for key, item in value.items():
            child_name = f"{layer_name}.{key}"
            new_dict[key] = _replace_value(
                child_name,
                item,
                qconfig,
                state,
                calibration_table,
            )
        return new_dict

    return value


def _convert_module_inplace(module, prefix, qconfig, state, calibration_table):
    for attr_name, value in list(module.__dict__.items()):
        if attr_name.startswith("_"):
            continue

        layer_name = f"{prefix}.{attr_name}" if prefix else attr_name

        new_value = _replace_value(
            layer_name,
            value,
            qconfig,
            state,
            calibration_table,
        )

        setattr(module, attr_name, new_value)


def quantize_model(
    model: Module,
    qconfig: QConfig = None,
    calibration_table=None,
):
    """
    FP32 Module -> INT8 Module

    支持：
    1. 动态激活量化：
        qconfig.activation_quant = "dynamic"
        calibration_table = None

    2. 静态 PTQ：
        qconfig.activation_quant = "static"
        calibration_table = calibrate_model(..., observe="input") 的结果
    """
    if qconfig is None:
        qconfig = QConfig()

    if not isinstance(model, Module):
        raise TypeError(f"model must be Module, got {type(model)}")

    if qconfig.activation_quant not in {"dynamic", "static"}:
        raise ValueError(
            "qconfig.activation_quant must be 'dynamic' or 'static'"
        )

    if qconfig.activation_quant == "static" and calibration_table is None:
        raise ValueError(
            "Static PTQ requires calibration_table. "
            "请先调用 calibrate_model(model, calib_loader, observe='input')。"
        )

    qmodel = copy.deepcopy(model) if qconfig.clone_model else model
    qmodel.eval()

    folded = 0
    if qconfig.fold_bn:
        folded = fold_dynamic_fused_conv_bn_for_inference_(
            qmodel,
            freeze=True,
            verbose=qconfig.verbose,
        )

    state = {
        "conv_seen": 0,
        "linear_seen": 0,
        "linear_total": _count_layers(qmodel, Linear),
    }

    _convert_module_inplace(
        qmodel,
        prefix="",
        qconfig=qconfig,
        state=state,
        calibration_table=calibration_table,
    )

    qmodel.eval()

    if qconfig.verbose:
        print(
            "[Quantization] INT8 model converted. "
            f"activation_quant={qconfig.activation_quant}, "
            f"folded_bn={folded}, "
            f"conv_seen={state['conv_seen']}, "
            f"linear_seen={state['linear_seen']}, "
            f"keep_last_linear_fp32={qconfig.keep_last_linear_fp32}"
        )

    return qmodel