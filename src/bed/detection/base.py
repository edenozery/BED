"""Detector protocol shared by all detection backends (ball, player, rim, pose)."""
from __future__ import annotations

from typing import List, Protocol

import numpy as np

from bed.common.detections import Detection


class Detector(Protocol):
    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> List[Detection]:
        """Run detection on a single BGR frame; return Detections in full-frame coordinates."""
        ...
