"""Resolve a ball trajectory using the configuration measured to work best.

One place where "how do we get the ball's position from detections" is decided, so
`bed track`, `bed classify-shots`, `bed track-possession` and the dataset builders
can't quietly drift onto different settings -- which is how `classify-shots` ended
up on `windowed_dp` (0.326 accuracy) while `track-possession` used `offline_dp`.

Defaults come from `scripts/eval_ball_tracking.py` on 330 hand-labeled frames:

    raw + SAMURAI-fill (max_gap 25)   0.951 accuracy   p90 12.6px   <- default
    bytetrack + SAMURAI-fill          0.948            p90 14.5
    raw + interp-fill                 0.919            p90 15.6
    raw detections alone              0.805            p90  5.4
    windowed_dp                       0.326

`max_gap=25` matters as much as the filler: at 15 the longest real detector gap is
excluded and SAMURAI's advantage over plain interpolation disappears entirely.

**Known limitation.** Every filler reports a ball on *every* frame it bridges,
including the ones where the ball is genuinely absent -- false-positive rate 1.000
on hand-labeled absent frames. Callers that care whether a ball exists (rather than
where it is) cannot rely on this; see `docs/` and the CLAUDE.md tracking section.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

from bed.common.detections import Detection
from bed.tracking.factory import select_strategy
from bed.tracking.interpolation import interpolate_gaps

logger = logging.getLogger(__name__)

DEFAULT_STRATEGY = "raw"
DEFAULT_FILL = "samurai"
DEFAULT_MAX_GAP = 25

FILL_MODES = ("samurai", "interp", "none")


def resolve_ball_track(
    detections_by_frame: Sequence[List[Detection]],
    video_path: Optional[str] = None,
    strategy: str = DEFAULT_STRATEGY,
    fill: str = DEFAULT_FILL,
    max_gap: int = DEFAULT_MAX_GAP,
    samurai_tracker=None,
) -> List[Optional[Detection]]:
    """Detections -> one ball position per frame (or None).

    `fill="samurai"` needs `video_path`; without it this falls back to linear
    interpolation rather than failing, since the caller still wants a trajectory.
    """
    if fill not in FILL_MODES:
        raise ValueError(f"Unknown fill mode '{fill}'. Choices: {FILL_MODES}")

    resolved = select_strategy(strategy).track(list(detections_by_frame))

    if fill == "none" or not max_gap:
        return resolved

    if fill == "samurai":
        if video_path is None:
            logger.warning("fill='samurai' needs video_path; using interpolation instead")
        else:
            from bed.tracking.samurai_bridge import bridge_gaps_with_samurai

            return bridge_gaps_with_samurai(
                resolved, video_path, max_gap=max_gap, tracker=samurai_tracker
            )

    return interpolate_gaps(resolved, max_gap=max_gap)
