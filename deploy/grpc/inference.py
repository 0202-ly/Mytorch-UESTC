"""Model loading and preprocessing for DonkeyCar gRPC inference."""

from __future__ import annotations

import io
import json
import os
import pickle
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.resnet import ResNet18Original
from mytorch.tensor import Tensor


@dataclass
class PredictionResult:
    steering: float
    throttle: float
    raw_steering: float
    latency_ms: float
    model_name: str


class DonkeyCarPredictor:
    """Small inference wrapper around the repo's MyTorch ResNet18 model."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        model=None,
        model_name: str = "mytorch_resnet18",
        output_dim: int = 1,
        device: str = "cpu",
        image_height: Optional[int] = None,
        image_width: Optional[int] = None,
        default_throttle: float = 0.2,
        clip_steering: bool = True,
        allow_random_init: bool = False,
    ):
        self.model_name = model_name
        self.model_path = model_path or ""
        self.metadata = self._read_checkpoint_metadata(model_path) if model_path else {}
        metadata_config = self._metadata_config()
        metadata_output_dim = metadata_config.get("output_dim")
        if metadata_output_dim is not None and int(output_dim) == 1:
            output_dim = int(metadata_output_dim)
        self.output_dim = int(output_dim)
        self.device = device
        self.image_height = image_height
        self.image_width = image_width
        self.default_throttle = float(default_throttle)
        self.clip_steering = bool(clip_steering)
        self.target_normalization = str(metadata_config.get("target_normalization", "none")).lower()
        self.target_mean = np.asarray(
            metadata_config.get("target_mean", [0.0] * self.output_dim),
            dtype=np.float32,
        ).reshape(-1)
        self.target_std = np.asarray(
            metadata_config.get("target_std", [1.0] * self.output_dim),
            dtype=np.float32,
        ).reshape(-1)
        if self.target_mean.size != self.output_dim:
            self.target_mean = np.zeros(self.output_dim, dtype=np.float32)
        if self.target_std.size != self.output_dim:
            self.target_std = np.ones(self.output_dim, dtype=np.float32)
        self.target_std = np.where(np.abs(self.target_std) > 1e-12, self.target_std, 1.0).astype(np.float32)

        self.model = model if model is not None else ResNet18Original(num_classes=self.output_dim)
        self.loaded_weights = False
        self.detail = "random-initialized model"

        if model_path:
            if not self._checkpoint_exists(model_path):
                if not allow_random_init:
                    raise FileNotFoundError(f"model checkpoint not found: {model_path}")
                self.detail = f"checkpoint missing, using random init: {model_path}"
            else:
                self._load_checkpoint(model_path)
                self.loaded_weights = True
                self.detail = f"loaded checkpoint: {model_path}"

        if hasattr(self.model, "eval"):
            self.model.eval()
        if device == "cuda" and hasattr(self.model, "cuda"):
            self.model.cuda()
        elif hasattr(self.model, "cpu"):
            self.model.cpu()

    def health(self) -> dict:
        return {
            "ready": True,
            "model_name": self.model_name,
            "model_path": self.model_path,
            "device": self.device,
            "version": "donkeycar-grpc-v1",
            "detail": self.detail,
            "output_dim": self.output_dim,
            "target_normalization": self.target_normalization,
        }

    @staticmethod
    def _checkpoint_exists(model_path: str) -> bool:
        path = Path(model_path)
        if path.exists():
            return True
        if path.suffix.lower() not in {".pkl", ".pickle"}:
            return path.with_suffix(".json").exists()
        return False

    def _load_checkpoint(self, model_path: str) -> None:
        path = Path(model_path)
        suffix = path.suffix.lower()
        if suffix in {".pkl", ".pickle"}:
            self._load_pickle_checkpoint(path)
            return

        prefix = path.with_suffix("") if suffix == ".json" else path
        self.model.load_state(str(prefix))

    def _metadata_config(self) -> dict:
        if not isinstance(self.metadata, dict):
            return {}
        config = self.metadata.get("config")
        return config if isinstance(config, dict) else self.metadata

    @staticmethod
    def _read_checkpoint_metadata(model_path: Optional[str]) -> dict:
        if not model_path:
            return {}
        path = Path(model_path)
        try:
            if path.suffix.lower() in {".pkl", ".pickle"} and path.exists():
                with path.open("rb") as f:
                    payload = pickle.load(f)
                if isinstance(payload, dict):
                    metadata = payload.get("metadata")
                    return metadata if isinstance(metadata, dict) else {}
            json_path = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
            if json_path.exists():
                with json_path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                metadata = payload.get("metadata") if isinstance(payload, dict) else None
                return metadata if isinstance(metadata, dict) else {}
        except Exception:
            return {}
        return {}

    def _load_pickle_checkpoint(self, path: Path) -> None:
        with path.open("rb") as f:
            payload = pickle.load(f)

        if isinstance(payload, dict) and payload.get("format") == "mytorch_full_state_v1":
            metadata = payload.get("metadata")
            if isinstance(metadata, dict):
                self.metadata = metadata
            self._load_state_dict_compat(payload["state"])
            return

        if isinstance(payload, dict) and "state" in payload:
            metadata = payload.get("metadata")
            if isinstance(metadata, dict):
                self.metadata = metadata
            self._load_state_dict_compat(payload["state"])
            return

        params = self.model.parameters()
        if len(payload) != len(params):
            raise ValueError("checkpoint tensor count does not match model parameters")
        for param, data in zip(params, payload):
            param.data = param.xp.array(data) if hasattr(param, "xp") else np.array(data)

    def _load_state_dict_compat(self, state: dict) -> None:
        try:
            self.model.load_state_dict(state, strict=True)
            return
        except RuntimeError:
            normalized = self._normalize_state_keys(state)
            if normalized == state:
                raise
        self.model.load_state_dict(normalized, strict=True)

    @staticmethod
    def _normalize_state_keys(state: dict) -> dict:
        return {
            re.sub(r"\.(\d+)(?=\.|$)", r"[\1]", name): value
            for name, value in state.items()
        }

    def image_bytes_to_nchw(self, image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise ValueError("image_bytes is empty")

        with Image.open(io.BytesIO(image_bytes)) as image:
            image = image.convert("RGB")
            if self.image_height and self.image_width:
                image = image.resize((int(self.image_width), int(self.image_height)))
            arr = np.asarray(image, dtype=np.float32)

        return self._hwc_to_nchw(arr)

    def values_to_nchw(
        self,
        values,
        height: int,
        width: int,
        channels: int,
        layout: str = "HWC",
    ) -> np.ndarray:
        height = int(height)
        width = int(width)
        channels = int(channels)
        if height <= 0 or width <= 0 or channels <= 0:
            raise ValueError("height, width and channels must be positive for tensor input")

        arr = np.asarray(values, dtype=np.float32)
        expected = height * width * channels
        if arr.size != expected:
            raise ValueError(f"tensor value count mismatch: expected {expected}, got {arr.size}")

        layout = (layout or "HWC").upper()
        if layout == "HWC":
            arr = arr.reshape(height, width, channels)
            return self._hwc_to_nchw(arr)
        if layout == "CHW":
            arr = arr.reshape(channels, height, width)
            return self._chw_to_nchw(arr)
        raise ValueError("layout must be HWC or CHW")

    def predict_array(self, nchw: np.ndarray, throttle_hint: float = 0.0) -> PredictionResult:
        if nchw.ndim != 4:
            raise ValueError(f"expected NCHW tensor with 4 dimensions, got shape {nchw.shape}")

        x = np.asarray(nchw, dtype=np.float32)
        start = time.perf_counter()
        tensor = Tensor(x, device=self.device, requires_grad=False)
        output = self.model(tensor)
        latency_ms = (time.perf_counter() - start) * 1000.0

        data = output.data
        if hasattr(data, "get"):
            data = data.get()
        values = self._denormalize_output(np.asarray(data).reshape(-1))
        raw_steering = float(values[0])
        steering = float(np.clip(raw_steering, -1.0, 1.0)) if self.clip_steering else raw_steering
        if throttle_hint:
            throttle = float(throttle_hint)
        elif values.size >= 2:
            throttle = float(values[1])
        else:
            throttle = self.default_throttle

        return PredictionResult(
            steering=steering,
            throttle=throttle,
            raw_steering=raw_steering,
            latency_ms=latency_ms,
            model_name=self.model_name,
        )

    def _denormalize_output(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if self.target_normalization == "none":
            return values
        limit = min(values.size, self.target_mean.size, self.target_std.size)
        out = values.copy()
        out[:limit] = out[:limit] * self.target_std[:limit] + self.target_mean[:limit]
        return out

    def _hwc_to_nchw(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim != 3:
            raise ValueError(f"expected HWC image array, got shape {arr.shape}")
        if arr.shape[2] != 3:
            raise ValueError(f"expected 3-channel RGB image, got shape {arr.shape}")
        arr = self._normalize_pixels(arr)
        return arr.transpose(2, 0, 1)[None, ...]

    def _chw_to_nchw(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim != 3:
            raise ValueError(f"expected CHW image array, got shape {arr.shape}")
        if arr.shape[0] != 3:
            raise ValueError(f"expected 3-channel RGB image, got shape {arr.shape}")
        arr = self._normalize_pixels(arr)
        return arr[None, ...]

    @staticmethod
    def _normalize_pixels(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size and float(np.nanmax(arr)) > 1.5:
            arr = arr / 255.0
        return arr


def request_image_to_nchw(predictor: DonkeyCarPredictor, image) -> np.ndarray:
    if image.image_bytes:
        return predictor.image_bytes_to_nchw(image.image_bytes)
    if image.values:
        return predictor.values_to_nchw(
            image.values,
            height=image.height,
            width=image.width,
            channels=image.channels,
            layout=image.layout or "HWC",
        )
    raise ValueError("request image must contain image_bytes or tensor values")
