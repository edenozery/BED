"""Select a ball-tracking strategy by name.

`raw` is the default and, measured against hand-labeled ground truth, the best:
frame-to-frame association scored *below* simply taking the highest-confidence
detection per frame (0.805 raw vs 0.779 / 0.746 / 0.326). The three association
strategies are kept because they may earn their place on noisier footage or a weaker
detector, but none of them should be chosen without measuring first --
`scripts/eval_ball_tracking.py`.
"""
from __future__ import annotations

from bed.tracking.base import BallTracker
from bed.tracking.bytetrack_strategy import ByteTrackStrategy
from bed.tracking.offline_dp_strategy import OfflineDPTracker
from bed.tracking.raw_strategy import RawDetectionStrategy
from bed.tracking.windowed_dp_strategy import WindowedDPTracker

_STRATEGIES = {
    "raw": RawDetectionStrategy,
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
