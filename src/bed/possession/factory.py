"""Select a possession-tracking strategy by name.

`bbox_state_machine` decides possession from the ball's center falling inside a
player's box; `pose_based` decides it from wrist proximity, which is a closer proxy
for actually holding the ball but needs a pose model and per-frame keypoints.
Mask refinement of the resulting spans is a separate pass -- see
`bed.possession.sam_refinement`.
"""
from __future__ import annotations

from bed.possession.base import PossessionTracker
from bed.possession.bbox_state_machine import PossessionStateMachine
from bed.possession.pose_based import PoseBasedPossession

_STRATEGIES = {
    "bbox_state_machine": PossessionStateMachine,
    "pose_based": PoseBasedPossession,
}


def select_strategy(name: str, **kwargs) -> PossessionTracker:
    try:
        cls = _STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown possession strategy '{name}'. Choices: {sorted(_STRATEGIES)}") from exc
    return cls(**kwargs)
