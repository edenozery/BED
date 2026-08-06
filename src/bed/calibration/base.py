"""Court calibration interface.

Deliberately standalone. Court calibration was 100% disconnected from every other
subsystem in the prototype (verified by repo-wide grep during the reorg audit), and
it stays that way here: it has its own CLI (`bed calibrate`) and is never imported
by the detection/tracking/possession pipeline. A homography is an artifact other
stages *may* consume later, not a pipeline stage they depend on.
"""
from __future__ import annotations

from typing import Optional, Protocol

import numpy as np

from bed.calibration.homography import Homography


class CourtCalibrator(Protocol):
    def calibrate(self, frame: np.ndarray) -> Optional[Homography]:
        """Estimate the court->image homography for a single frame, or None if the
        court could not be located confidently enough."""
        ...
