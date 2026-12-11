"""Run the drone-detector YOLO model on one frame and return plain numpy detections."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = Path(os.environ.get("DRONE_WEIGHTS", Path(__file__).resolve().parent.parent / "models" / "drone-yolo26n-v2.pt"))


class Detector:
    """Thin wrapper around an Ultralytics YOLO model (.pt, .onnx or .mlpackage).

    `detect(frame)` returns an (N, 5) float array of [x1, y1, x2, y2, conf] in
    frame pixels, and remembers how long the call took in `last_ms`.
    """

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, imgsz: int = 640, conf: float = 0.1, device: str | None = None):
        from ultralytics import YOLO

        self.weights = Path(weights)
        self.model = YOLO(str(weights), task="detect")
        self.imgsz = imgsz
        # Low on purpose: the tracker's two-stage matching uses weak detections to keep
        # existing tracks alive, and only starts new tracks from confident ones.
        self.conf = conf
        self.device = device
        self.last_ms = 0.0

    @property
    def name(self) -> str:
        return self.weights.stem

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        b = r.boxes
        out = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], axis=1) if len(b) else np.zeros((0, 5))
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out.astype(np.float32)
