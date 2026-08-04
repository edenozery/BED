"""Select a ball-tracking strategy by name.

Keeps the orchestrator decoupled from any one concrete tracker implementation --
see `bed.tracking.base.BallTracker` for why three different strategies coexist.
"""
from __future__ import annotations

from bed.tracking.base import BallTracker
from bed.tracking.bytetrack_strategy import ByteTrackStrategy
from bed.tracking.offline_dp_strategy import OfflineDPTracker
from bed.tracking.windowed_dp_strategy import WindowedDPTracker

_STRATEGIES = {
    "bytetrack": ByteTrackStrategy,
    "offline_dp": OfflineDPTracker,
    "windowed_dp": WindowedDPTracker,
}


def select_strategy(name: str, **kwargs) -> BallTracker:
    try:
        cls = _STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown tracking strategy '{name}'. Choices: {sorted(_STRATEGIES)}") from exc
    return cls(**kwargs)
