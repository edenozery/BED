"""Player detector: tiled YOLO wrapper wired to the `player_detector` model-registry
entry (2-class: player, referee)."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from bed.common.detections import Detection
from bed.common.registry import ModelRegistry
from bed.detection.yolo_backend import TiledYoloDetector

PLAYER_CLASS_ID = 0
REFEREE_CLASS_ID = 1


class PlayerDetector:
    def __init__(self, version: str = "latest", device: Optional[str] = None, **kwargs):
        entry = ModelRegistry().get("detection", "player_detector", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(f"Player detector weights not found: {entry.path}")
        self._backend = TiledYoloDetector(weights=str(entry.path), device=device, **kwargs)

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> List[Detection]:
        return self._backend.detect(frame, frame_idx)

    def detect_players(self, frame: np.ndarray, frame_idx: int = 0) -> List[Detection]:
        return [d for d in self.detect(frame, frame_idx) if d.cls == PLAYER_CLASS_ID]
