"""PossessionTracker protocol shared by all possession-tracking strategies.

Three strategies exist in the original prototype, in increasing sophistication and
decreasing confidence they actually work end to end: a bbox-overlap state machine
(stable, ported in Phase 3a); a SAM/SAM2-refined possessor bbox (Phase 3b -- MPS
support for the SAM2/SAMURAI backend is unverified); and a pose/hand-keypoint-based
possession trigger (Phase 3c, needs a real refactor rather than a straight port).
`factory.select_strategy` lets callers pick one without hardcoding it.
"""
from __future__ import annotations

from typing import List, Optional, Protocol

from bed.common.detections import Detection


class PossessionTracker(Protocol):
    def update(self, ball: Optional[Detection], players: List[Detection]) -> Optional[Detection]:
        """Advance the tracker by one frame given the current ball detection (or
        None) and all player detections in that frame. Returns the Detection of
        whichever player currently has possession, or None."""
        ...
