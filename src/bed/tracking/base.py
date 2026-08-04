"""BallTracker protocol shared by all ball-tracking strategies.

The original prototype had three unreconciled tracker implementations solving the
same problem -- resolve which single detection is "the ball" per frame despite
missing detections and false positives -- with different tradeoffs: cheap/online
(ByteTrack-style greedy matching), offline full-video Viterbi smoothing (with
scene-cut awareness), and windowed Viterbi with appearance similarity. This protocol
lets callers (and `factory.select_strategy`) swap between them without hardcoding one.
"""
from __future__ import annotations

from typing import List, Optional, Protocol

from bed.common.detections import Detection


class BallTracker(Protocol):
    def track(self, detections_by_frame: List[List[Detection]], **kwargs) -> List[Optional[Detection]]:
        """Given, for each frame index, the candidate ball detections in that frame
        (possibly empty, or containing several false positives), return a single
        resolved Detection per frame (or None where the ball could not be resolved).

        `len(result) == len(detections_by_frame)`.
        """
        ...
