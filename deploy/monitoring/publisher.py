"""Realtime training-state publisher for the DonkeyCar dashboard backend.

The publisher writes newline-delimited JSON events plus a compact latest.json
snapshot. The HTTP/SSE backend in server.py reads these files, so training and
dashboard serving can run as independent processes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover - deployment requirements include pillow
    Image = None
    ImageDraw = None


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        try:
            value = value.cpu()
        except Exception:
            pass
    if hasattr(value, "numpy"):
        try:
            return np.asarray(value.numpy())
        except Exception:
            pass
    if hasattr(value, "data"):
        value = value.data
    if hasattr(value, "get"):
        value = value.get()
    try:
        return np.asarray(value)
    except Exception:
        return None


def scalar(value: Any) -> Optional[float]:
    arr = to_numpy(value)
    if arr is None or arr.size == 0:
        return None
    return float(arr.reshape(-1)[0])


def _iter_mytorch_tensors(model: Any) -> Iterable[Tuple[str, Any]]:
    seen = set()

    def visit(obj, prefix):
        obj_id = id(obj)
        if obj_id in seen:
            return
        if hasattr(obj, "data") and hasattr(obj, "requires_grad") and hasattr(obj, "grad"):
            seen.add(obj_id)
            yield prefix, obj
            return
        if hasattr(obj, "__dict__"):
            seen.add(obj_id)
            for name, value in obj.__dict__.items():
                if name.startswith("_"):
                    continue
                child_prefix = f"{prefix}.{name}" if prefix else name
                yield from visit(value, child_prefix)
        elif isinstance(obj, (list, tuple)):
            seen.add(obj_id)
            for idx, value in enumerate(obj):
                child_prefix = f"{prefix}.{idx}" if prefix else str(idx)
                yield from visit(value, child_prefix)
        elif isinstance(obj, dict):
            seen.add(obj_id)
            for key, value in obj.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                yield from visit(value, child_prefix)

    yield from visit(model, "")


def named_parameter_arrays(model: Any) -> Iterable[Tuple[str, np.ndarray, Optional[np.ndarray]]]:
    if hasattr(model, "named_parameters"):
        try:
            for name, param in model.named_parameters():
                yield name, to_numpy(param), to_numpy(getattr(param, "grad", None))
            return
        except Exception:
            pass

    for name, tensor in _iter_mytorch_tensors(model):
        if not name:
            continue
        yield name, to_numpy(tensor), to_numpy(getattr(tensor, "grad", None))


def choose_layer(
    model: Any,
    preferred_layer: str,
) -> Tuple[Optional[str], Optional[np.ndarray], Optional[np.ndarray]]:
    params = [
        (name, weight, grad)
        for name, weight, grad in named_parameter_arrays(model)
        if weight is not None and np.asarray(weight).size > 0
    ]
    if not params:
        return None, None, None

    preferred_layer = preferred_layer or ""
    for name, weight, grad in params:
        if name == preferred_layer:
            return name, weight, grad
    if preferred_layer:
        for name, weight, grad in params:
            if preferred_layer in name:
                return name, weight, grad
    for name, weight, grad in params:
        if "conv1.weight" in name or name.endswith(".conv1.weight"):
            return name, weight, grad
    for name, weight, grad in params:
        if "weight" in name:
            return name, weight, grad
    return params[0]


def histogram_payload(name: Optional[str], values: Optional[np.ndarray], bins: int) -> Optional[Dict[str, Any]]:
    if name is None or values is None:
        return None
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    counts, edges = np.histogram(arr, bins=max(2, int(bins)))
    return {
        "layer": name,
        "counts": counts.astype(int).tolist(),
        "edges": [float(v) for v in edges.tolist()],
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "numel": int(arr.size),
    }


def matrix_payload(name: Optional[str], values: Optional[np.ndarray], size: int) -> Optional[Dict[str, Any]]:
    if name is None or values is None:
        return None
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim == 0:
        mat = arr.reshape(1, 1)
    elif arr.ndim == 1:
        mat = arr.reshape(1, -1)
    elif arr.ndim == 2:
        mat = arr
    else:
        mat = arr.reshape(arr.shape[0], -1)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    rows = np.linspace(0, mat.shape[0] - 1, min(max(1, int(size)), mat.shape[0])).astype(int)
    cols = np.linspace(0, mat.shape[1] - 1, min(max(1, int(size)), mat.shape[1])).astype(int)
    sampled = mat[np.ix_(rows, cols)]
    return {
        "layer": name,
        "values": sampled.tolist(),
        "rows": int(sampled.shape[0]),
        "cols": int(sampled.shape[1]),
        "min": float(sampled.min()) if sampled.size else 0.0,
        "max": float(sampled.max()) if sampled.size else 0.0,
    }


def image_payload(batch: Any, prediction: Any = None, target: Any = None) -> Optional[Dict[str, Any]]:
    if Image is None:
        return None
    arr = to_numpy(batch)
    if arr is None or arr.size == 0:
        return None
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        return None
    if arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] != 3:
        return None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.max(initial=0.0) <= 1.5:
        arr = arr * 255.0
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, mode="RGB")

    pred_val = scalar(prediction)
    target_val = scalar(target)
    if ImageDraw is not None and (pred_val is not None or target_val is not None):
        draw = ImageDraw.Draw(image)
        text = []
        if pred_val is not None:
            text.append(f"pred: {pred_val:.4f}")
        if target_val is not None:
            text.append(f"target: {target_val:.4f}")
        draw.rectangle((4, 4, 180, 42), fill=(0, 0, 0))
        draw.text((8, 8), "  ".join(text), fill=(255, 255, 255))

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return {
        "format": "png",
        "width": image.width,
        "height": image.height,
        "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "prediction": pred_val,
        "target": target_val,
    }


def gpu_percent(resource: Optional[Dict[str, Any]]) -> Optional[float]:
    if not resource:
        return None
    for key in ("gpu_utilization_percent", "gpu_percent"):
        if resource.get(key) is not None:
            return float(resource[key])
    used = resource.get("gpu_used_mb")
    total = resource.get("gpu_total_mb")
    if used is not None and total not in (None, 0):
        return float(used) / float(total) * 100.0
    return None


@dataclass
class TrainingMonitorConfig:
    events_path: str
    layer: str = "conv1.weight"
    publish_interval: int = 1
    image_interval: int = 5
    histogram_bins: int = 24
    heatmap_size: int = 10
    max_history_points: int = 500


class TrainingMonitorPublisher:
    def __init__(self, config: TrainingMonitorConfig):
        self.config = config
        self.events_path = os.path.abspath(config.events_path)
        self.latest_path = os.path.splitext(self.events_path)[0] + ".latest.json"
        self.sequence = 0
        self.started_at = time.time()
        self.state: Dict[str, Any] = {
            "status": "initializing",
            "backend": None,
            "model_name": None,
            "started_at": self.started_at,
            "elapsed_sec": 0.0,
            "epoch": 0,
            "total_epochs": 0,
            "batch": 0,
            "total_batches": 0,
            "lr": None,
            "train_loss": None,
            "val_loss": None,
            "gpu_utilization_percent": None,
            "loss_history": [],
            "weight_histogram": None,
            "gradient_heatmap": None,
            "current_input": None,
            "resource": {},
        }
        os.makedirs(os.path.dirname(self.events_path), exist_ok=True)
        with open(self.events_path, "w", encoding="utf-8") as f:
            f.write("")

    def publish_start(
        self,
        backend: str,
        model_name: str,
        config: Dict[str, Any],
        output_dir: str,
        train_size: int,
        val_size: int,
        total_epochs: int,
        total_batches: int,
    ):
        self.state.update({
            "status": "training",
            "backend": backend,
            "model_name": model_name,
            "output_dir": output_dir,
            "train_size": int(train_size),
            "val_size": int(val_size),
            "total_epochs": int(total_epochs),
            "total_batches": int(total_batches),
            "config": config,
        })
        self._emit("start", {"message": "training started"})

    def publish_batch(
        self,
        backend: str,
        model: Any,
        epoch: int,
        total_epochs: int,
        batch: int,
        total_batches: int,
        lr: float,
        loss: Any,
        input_batch: Any,
        target_batch: Any,
        prediction_batch: Any,
        resource: Optional[Dict[str, Any]] = None,
        timings: Optional[Dict[str, Any]] = None,
    ):
        interval = max(1, int(self.config.publish_interval))
        if batch != 1 and batch % interval != 0:
            return

        loss_value = scalar(loss)
        layer_name, weights, grads = choose_layer(model, self.config.layer)
        image = None
        if self.config.image_interval > 0 and (batch == 1 or batch % self.config.image_interval == 0):
            image = image_payload(input_batch, prediction_batch, target_batch)

        point = {
            "backend": backend,
            "epoch": int(epoch),
            "batch": int(batch),
            "step": self.sequence + 1,
            "train_loss": loss_value,
            "val_loss": self.state.get("val_loss"),
            "elapsed_sec": time.time() - self.started_at,
        }
        self.state["loss_history"].append(point)
        max_points = max(1, int(self.config.max_history_points))
        self.state["loss_history"] = self.state["loss_history"][-max_points:]

        self.state.update({
            "status": "training",
            "backend": backend,
            "elapsed_sec": time.time() - self.started_at,
            "epoch": int(epoch),
            "total_epochs": int(total_epochs),
            "batch": int(batch),
            "total_batches": int(total_batches),
            "lr": float(lr),
            "train_loss": loss_value,
            "gpu_utilization_percent": gpu_percent(resource),
            "resource": resource or {},
            "timings": timings or {},
            "weight_histogram": histogram_payload(layer_name, weights, self.config.histogram_bins),
            "gradient_heatmap": matrix_payload(layer_name, grads, self.config.heatmap_size),
        })
        if image is not None:
            self.state["current_input"] = image
        self._emit("batch", {"point": point})

    def publish_epoch(
        self,
        backend: str,
        epoch: int,
        total_epochs: int,
        train_metrics: Dict[str, Any],
        val_metrics: Dict[str, Any],
    ):
        train_loss = train_metrics.get("mse")
        val_loss = val_metrics.get("mse")
        self.state.update({
            "status": "validating" if epoch < total_epochs else "training",
            "backend": backend,
            "elapsed_sec": time.time() - self.started_at,
            "epoch": int(epoch),
            "total_epochs": int(total_epochs),
            "train_loss": float(train_loss) if train_loss is not None else self.state.get("train_loss"),
            "val_loss": float(val_loss) if val_loss is not None else self.state.get("val_loss"),
            "last_epoch_metrics": {
                "train": train_metrics,
                "val": val_metrics,
            },
        })
        self._emit("epoch", {
            "epoch": int(epoch),
            "train": train_metrics,
            "val": val_metrics,
        })

    def publish_end(self, status: str = "completed", result: Optional[Dict[str, Any]] = None):
        self.state.update({
            "status": status,
            "elapsed_sec": time.time() - self.started_at,
            "result": result or {},
        })
        self._emit(status, {"result": result or {}})

    def _emit(self, event_type: str, payload: Dict[str, Any]):
        self.sequence += 1
        event = {
            "sequence": self.sequence,
            "event": event_type,
            "time": time.time(),
            "state": deepcopy(self.state),
            "payload": payload,
        }
        line = json.dumps(event, ensure_ascii=False, default=json_default)
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self._write_latest(event)

    def _write_latest(self, event: Dict[str, Any]):
        directory = os.path.dirname(self.latest_path)
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".latest.", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(event, f, ensure_ascii=False, default=json_default)
            os.replace(tmp_path, self.latest_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


class NoopTrainingMonitor:
    events_path = None
    latest_path = None

    def publish_start(self, *args, **kwargs):
        return None

    def publish_batch(self, *args, **kwargs):
        return None

    def publish_epoch(self, *args, **kwargs):
        return None

    def publish_end(self, *args, **kwargs):
        return None


def build_monitor(
    events_path: Optional[str],
    default_events_path: str,
    layer: str = "conv1.weight",
    publish_interval: int = 1,
    image_interval: int = 5,
    histogram_bins: int = 24,
    heatmap_size: int = 10,
) -> TrainingMonitorPublisher | NoopTrainingMonitor:
    if events_path is not None and str(events_path).lower() in {"", "off", "none", "disabled"}:
        return NoopTrainingMonitor()
    path = events_path or default_events_path
    return TrainingMonitorPublisher(
        TrainingMonitorConfig(
            events_path=path,
            layer=layer,
            publish_interval=publish_interval,
            image_interval=image_interval,
            histogram_bins=histogram_bins,
            heatmap_size=heatmap_size,
        )
    )
