"""PossessionTracker protocol shared by all possession-tracking strategies.

Two strategies decide *who* has the ball, and both are ported and verified:
`bbox_state_machine` (the ball's centre falls inside a player's box) and `pose_based`
(wrist proximity, a closer proxy for actually holding it). They share the NONE ->
CANDIDATE -> POSSESSOR skeleton in `state_machine.py` and supply only their predicates.
`factory.select_strategy` lets callers pick one without hardcoding it.

Refining the resulting spans with SAM/SAM2 is a *separate* pass (`sam_refinement`), not
something the state machine drives -- a deliberate deviation from the prototype. SAM2 +
SAMURAI is verified on MPS at 0.39 s/frame; see `docs/samurai_setup.md`.

**Neither strategy is wired into `bed analyze`.** The pipeline caches player detections
(`bed.pipeline.stages.players_by_frame`) but has no possession stage -- see CLAUDE.md's
"Possession: the next subsystem" for what that would take and what to check first.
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
