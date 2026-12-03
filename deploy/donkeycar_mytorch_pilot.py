"""DonkeyCar Part for running a trained MyTorch ResNet18 pilot.

Add this part to a DonkeyCar vehicle pipeline so camera frames produce
``pilot/angle`` and ``pilot/throttle``. The checkpoint metadata is used to
restore output_dim and target normalization, so models trained with normalized
angle/throttle labels can be deployed without manual post-processing.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from deploy.grpc.inference import DonkeyCarPredictor


class MyTorchResNet18Pilot:
    """DonkeyCar-compatible pilot part.

    DonkeyCar calls ``run(image_array)`` with an HWC camera frame. This class
    returns ``(angle, throttle)`` for ``pilot/angle`` and ``pilot/throttle``.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        image_height: int = 120,
        image_width: int = 160,
        steering_scale: float = 1.0,
        throttle_scale: float = 1.0,
        min_throttle: Optional[float] = 0.0,
        max_throttle: Optional[float] = 1.0,
        clip_steering: bool = True,
        default_throttle: float = 0.0,
    ):
        self.predictor = DonkeyCarPredictor(
            model_path=model_path,
            device=device,
            image_height=image_height,
            image_width=image_width,
            default_throttle=default_throttle,
            clip_steering=clip_steering,
        )
        self.steering_scale = float(steering_scale)
        self.throttle_scale = float(throttle_scale)
        self.min_throttle = min_throttle
        self.max_throttle = max_throttle

    def run(self, image_array) -> Tuple[float, float]:
        if image_array is None:
            return 0.0, 0.0

        arr = np.asarray(image_array)
        nchw = self.predictor._hwc_to_nchw(arr)
        result = self.predictor.predict_array(nchw)

        angle = float(result.steering) * self.steering_scale
        throttle = float(result.throttle) * self.throttle_scale
        if self.min_throttle is not None:
            throttle = max(float(self.min_throttle), throttle)
        if self.max_throttle is not None:
            throttle = min(float(self.max_throttle), throttle)
        return angle, throttle

    def run_threaded(self, image_array) -> Tuple[float, float]:
        return self.run(image_array)

    def shutdown(self):
        pass
