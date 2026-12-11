"""Multi-object trackers that give each drone a stable ID across frames.

Wraps Ultralytics' ByteTrack and BoT-SORT so they can be fed detections from
any source (the live detector, or a cached detection file during benchmarks),
with settings loaded from configs/*.yaml.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


class _Dets:
    """The minimal Results-like object Ultralytics trackers expect."""

    def __init__(self, xyxyc: np.ndarray):
        xyxyc = np.asarray(xyxyc, dtype=np.float32).reshape(-1, 5)
        self.xyxy = xyxyc[:, :4]
        self.conf = xyxyc[:, 4]
        self.cls = np.zeros(len(xyxyc), dtype=np.float32)
        wh = self.xyxy[:, 2:4] - self.xyxy[:, 0:2]
        self.xywh = np.concatenate([self.xyxy[:, 0:2] + wh / 2, wh], axis=1)
        self._raw = xyxyc

    def __len__(self) -> int:
        return len(self._raw)

    def __getitem__(self, idx):
        return _Dets(self._raw[idx])


def load_config(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = CONFIG_DIR / (name_or_path if name_or_path.endswith(".yaml") else f"{name_or_path}.yaml")
    with open(p) as f:
        return yaml.safe_load(f)


class Tracker:
    """`update(dets, frame)` takes (N, 5) [x1, y1, x2, y2, conf] detections and
    returns (M, 6) [x1, y1, x2, y2, track_id, conf] for the tracks seen this frame."""

    def __init__(self, config: str | dict = "bytetrack-drone", fps: float = 30.0):
        from ultralytics.utils import IterableSimpleNamespace

        cfg = dict(load_config(config) if isinstance(config, str) else config)
        self.name = cfg.pop("name", cfg["tracker_type"])
        # Configs give the lost-track buffer in seconds so they work at any frame rate.
        if "track_buffer_s" in cfg:
            cfg["track_buffer"] = max(1, round(cfg.pop("track_buffer_s") * fps))
        defaults = {"fuse_score": True, "gmc_method": "none", "proximity_thresh": 0.5, "appearance_thresh": 0.8,
                    "with_reid": False, "model": "auto"}
        args = IterableSimpleNamespace(**{**defaults, **cfg})
        if cfg["tracker_type"] == "bytetrack":
            from ultralytics.trackers.byte_tracker import BYTETracker

            self._t = BYTETracker(args)
        elif cfg["tracker_type"] == "botsort":
            from ultralytics.trackers.bot_sort import BOTSORT

            self._t = BOTSORT(args)
        else:
            raise ValueError(f"unknown tracker_type {cfg['tracker_type']!r}")
        self.config = cfg

    def update(self, dets: np.ndarray, frame: np.ndarray | None = None) -> np.ndarray:
        out = self._t.update(_Dets(dets), frame)
        if len(out) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return np.asarray(out[:, :6], dtype=np.float32)
