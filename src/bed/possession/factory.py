"""Select a possession-tracking strategy by name.

Only `bbox_state_machine` is ported so far (Phase 3a). `sam_refinement` (Phase 3b)
and `pose_based` (Phase 3c) will be added here as they land.
"""
from __future__ import annotations

from bed.possession.base import PossessionTracker
from bed.possession.bbox_state_machine import PossessionStateMachine

_STRATEGIES = {
    "bbox_state_machine": PossessionStateMachine,
}


def select_strategy(name: str, **kwargs) -> PossessionTracker:
    try:
        cls = _STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown possession strategy '{name}'. Choices: {sorted(_STRATEGIES)}") from exc
    return cls(**kwargs)
