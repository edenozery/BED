"""Ball detector: tiled YOLO wrapper wired to the `ball_detector` model-registry entry."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from bed.common.detections import Detection
from bed.common.registry import ModelRegistry
from bed.detection.yolo_backend import TiledYoloDetector

BALL_CLASS_ID = 0


class BallDetector:
    def __init__(self, version: str = "latest", device: Optional[str] = None, **kwargs):
        entry = ModelRegistry().get("detection", "ball_detector", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(f"Ball detector weights not found: {entry.path}")
        self._backend = TiledYoloDetector(weights=str(entry.path), device=device, **kwargs)

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> List[Detection]:
        return self._backend.detect(frame, frame_idx)

    def detect_best(self, frame: np.ndarray, frame_idx: int = 0) -> Optional[Detection]:
        """Return the single highest-confidence ball detection in the frame, or None."""
        candidates = [d for d in self.detect(frame, frame_idx) if d.cls == BALL_CLASS_ID]
        return max(candidates, key=lambda d: d.conf) if candidates else None
