# mytorch/calibration.py
"""
INT8 后训练量化校准模块。

职责：
1. 不修改训练流程。
2. 不修改 Tensor / Function / Module 核心逻辑。
3. 只在推理前使用少量真实数据统计激活范围。
4. 输出每一层的 activation scale，供 INT8 静态量化推理使用。

典型使用：
    from mytorch.calibration import calibrate_model, save_calibration_table

    calib_table = calibrate_model(
        model,
        calib_loader,
        num_batches=32,
        target_layer_types=("Conv2d", "Linear"),
    )

    save_calibration_table(calib_table, "results/calibration_table.json")
"""

import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from mytorch.tensor import Tensor
from mytorch.modules import Module


INT8_QMAX = 127
INT8_QMIN = -127
EPS = 1e-8


def _to_numpy(x: Any) -> np.ndarray:
    """
    将 MyTorch Tensor / numpy / cupy 数据统一转成 numpy。
    """
    if isinstance(x, Tensor):
        x = x.data

    if hasattr(x, "get"):
        x = x.get()

    return np.asarray(x)


def _iter_tensors(obj: Any):
    """
    从 Tensor / list / tuple / dict 中递归取出 Tensor。
    有些模型输出可能是 tuple 或 dict，这里统一处理。
    """
    if isinstance(obj, Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _iter_tensors(item)


def _default_input_getter(batch: Any) -> Any:
    """
    从 DataLoader batch 中取模型输入。

    你的 DataLoader 通常返回：
        (images, labels)
    或者：
        [images, labels]

    所以默认取 batch[0]。
    """
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


@dataclass
class LayerCalibrationInfo:
    """
    单层校准结果。
    """
    name: str
    layer_type: str

    min_val: float
    max_val: float
    max_abs: float

    scale: float
    zero_point: int

    num_batches: int
    num_tensors: int


class MinMaxObserver:
    """
    最简单稳定的激活观察器。

    对称 INT8 量化：
        scale = max(abs(x)) / 127
        zero_point = 0
    """

    def __init__(self, name: str, layer_type: str):
        self.name = name
        self.layer_type = layer_type

        self.min_val = float("inf")
        self.max_val = float("-inf")
        self.max_abs = 0.0

        self.num_batches = 0
        self.num_tensors = 0

    def update(self, value: Any):
        """
        更新当前层的激活统计。
        """
        updated = False

        for tensor in _iter_tensors(value):
            arr = _to_numpy(tensor).astype(np.float32)

            if arr.size == 0:
                continue

            cur_min = float(np.min(arr))
            cur_max = float(np.max(arr))
            cur_max_abs = float(np.max(np.abs(arr)))

            self.min_val = min(self.min_val, cur_min)
            self.max_val = max(self.max_val, cur_max)
            self.max_abs = max(self.max_abs, cur_max_abs)

            self.num_tensors += 1
            updated = True

        if updated:
            self.num_batches += 1

    def calculate_qparams(self) -> LayerCalibrationInfo:
        """
        计算 INT8 对称量化参数。
        """
        safe_max_abs = max(self.max_abs, EPS)
        scale = safe_max_abs / INT8_QMAX

        return LayerCalibrationInfo(
            name=self.name,
            layer_type=self.layer_type,
            min_val=float(self.min_val if self.min_val != float("inf") else 0.0),
            max_val=float(self.max_val if self.max_val != float("-inf") else 0.0),
            max_abs=float(self.max_abs),
            scale=float(scale),
            zero_point=0,
            num_batches=int(self.num_batches),
            num_tensors=int(self.num_tensors),
        )


def _iter_named_modules(root: Module):
    """
    递归遍历模型中的所有子模块，支持 Module / list / tuple / dict。

    返回：
        module_name, module
    """
    visited = set()

    def visit(obj: Any, prefix: str):
        if not isinstance(obj, Module):
            return

        obj_id = id(obj)
        if obj_id in visited:
            return

        visited.add(obj_id)

        if prefix:
            yield prefix, obj

        for attr_name, value in obj.__dict__.items():
            if attr_name.startswith("_"):
                continue

            child_prefix = f"{prefix}.{attr_name}" if prefix else attr_name

            if isinstance(value, Module):
                yield from visit(value, child_prefix)

            elif isinstance(value, (list, tuple)):
                for idx, item in enumerate(value):
                    item_prefix = f"{child_prefix}.{idx}"
                    yield from visit(item, item_prefix)

            elif isinstance(value, dict):
                for key, item in value.items():
                    item_prefix = f"{child_prefix}.{key}"
                    yield from visit(item, item_prefix)

    yield from visit(root, "")


def _match_target_layer(module: Module, target_layer_types: Tuple[str, ...]) -> bool:
    """
    判断当前层是否需要校准。

    默认通过类名匹配：
        Conv2d
        Linear
    """
    return module.__class__.__name__ in target_layer_types


def _patch_forward_for_observer(
    module: Module,
    observer: MinMaxObserver,
    observe: str = "output",
):
    """
    临时 patch 某个 module.forward，用于捕获输入或输出激活。

    observe:
        "output"：统计层输出激活，推荐
        "input" ：统计层输入激活
    """
    if observe not in {"input", "output"}:
        raise ValueError("observe must be 'input' or 'output'")

    original_forward = module.forward

    def patched_forward(*args, **kwargs):
        if observe == "input":
            if args:
                observer.update(args[0])

        result = original_forward(*args, **kwargs)

        if observe == "output":
            observer.update(result)

        return result

    module.forward = patched_forward

    return original_forward


def calibrate_model(
    model: Module,
    data_loader: Iterable,
    num_batches: int = 32,
    target_layer_types: Tuple[str, ...] = ("Conv2d", "Linear"),
    input_getter: Optional[Callable[[Any], Any]] = None,
    observe: str = "output",
    verbose: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    校准模型激活范围。

    Args:
        model:
            FP32 模型。

        data_loader:
            校准数据加载器。
            可以直接用验证集 DataLoader 或训练集前若干 batch。

        num_batches:
            使用多少个 batch 做校准。
            一般 16、32、64 都可以。

        target_layer_types:
            需要统计的层类型。
            第一版建议只统计 Conv2d 和 Linear。

        input_getter:
            从 batch 中取输入的函数。
            默认 batch[0]。

        observe:
            "output"：统计层输出激活，推荐。
            "input" ：统计层输入激活。

        verbose:
            是否打印校准过程。

    Returns:
        calibration_table:
            {
                "layer_name": {
                    "name": ...,
                    "layer_type": ...,
                    "min_val": ...,
                    "max_val": ...,
                    "max_abs": ...,
                    "scale": ...,
                    "zero_point": 0,
                    "num_batches": ...,
                    "num_tensors": ...
                }
            }
    """
    if input_getter is None:
        input_getter = _default_input_getter

    if not isinstance(model, Module):
        raise TypeError(f"model must be mytorch.modules.Module, got {type(model)}")

    was_training = bool(getattr(model, "training", False))
    model.eval()

    observers: Dict[str, MinMaxObserver] = {}
    original_forwards: List[Tuple[Module, Callable]] = []

    # 1. 给目标层安装 observer
    for name, module in _iter_named_modules(model):
        if _match_target_layer(module, target_layer_types):
            observer = MinMaxObserver(
                name=name,
                layer_type=module.__class__.__name__,
            )
            observers[name] = observer

            original_forward = _patch_forward_for_observer(
                module=module,
                observer=observer,
                observe=observe,
            )
            original_forwards.append((module, original_forward))

    if verbose:
        print(
            f"[Calibration] target layers={len(observers)}, "
            f"observe={observe}, "
            f"num_batches={num_batches}"
        )

    start_time = time.perf_counter()

    try:
        # 2. 跑前向推理，收集激活范围
        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= num_batches:
                break

            x = input_getter(batch)

            if isinstance(x, Tensor):
                x.requires_grad = False

            _ = model(x)

            if verbose and (batch_idx + 1) % 10 == 0:
                print(f"[Calibration] processed {batch_idx + 1} batches")

    finally:
        # 3. 无论是否异常，都必须恢复原始 forward
        for module, original_forward in original_forwards:
            module.forward = original_forward

        if was_training:
            model.train()
        else:
            model.eval()

    elapsed = time.perf_counter() - start_time

    # 4. 汇总 calibration table
    calibration_table: Dict[str, Dict[str, Any]] = {}

    for name, observer in observers.items():
        info = observer.calculate_qparams()
        calibration_table[name] = asdict(info)

    if verbose:
        print(
            f"[Calibration] finished in {elapsed:.3f}s, "
            f"calibrated_layers={len(calibration_table)}"
        )

    return calibration_table


def save_calibration_table(
    calibration_table: Dict[str, Dict[str, Any]],
    path: str,
):
    """
    保存校准表为 JSON。
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            calibration_table,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"[Calibration] saved calibration table to: {path}")


def load_calibration_table(path: str) -> Dict[str, Dict[str, Any]]:
    """
    从 JSON 加载校准表。
    """
    with open(path, "r", encoding="utf-8") as f:
        table = json.load(f)

    return table


def get_activation_scale(
    calibration_table: Dict[str, Dict[str, Any]],
    layer_name: str,
    default: Optional[float] = None,
) -> float:
    """
    从校准表中读取某一层的 activation scale。
    """
    if layer_name not in calibration_table:
        if default is not None:
            return float(default)
        raise KeyError(f"layer_name not found in calibration table: {layer_name}")

    return float(calibration_table[layer_name]["scale"])


def print_calibration_summary(
    calibration_table: Dict[str, Dict[str, Any]],
    top_k: int = 20,
):
    """
    打印校准结果摘要，方便报告和调试。
    """
    print("\n[Calibration Summary]")
    print("=" * 90)
    print(
        f"{'Layer':40s} "
        f"{'Type':12s} "
        f"{'Min':>10s} "
        f"{'Max':>10s} "
        f"{'MaxAbs':>10s} "
        f"{'Scale':>12s}"
    )
    print("-" * 90)

    items = list(calibration_table.items())

    for name, info in items[:top_k]:
        print(
            f"{name[:40]:40s} "
            f"{info['layer_type']:12s} "
            f"{info['min_val']:10.4f} "
            f"{info['max_val']:10.4f} "
            f"{info['max_abs']:10.4f} "
            f"{info['scale']:12.6e}"
        )

    if len(items) > top_k:
        print(f"... remaining {len(items) - top_k} layers omitted")

    print("=" * 90 + "\n")