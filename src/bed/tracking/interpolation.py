"""Fill short gaps in a resolved ball trajectory.

A YOLO ball detector misses a lot of frames (on the sample footage used during the
reorg: 20/90 frames detected, longest consecutive run 8 frames). Downstream stages
that need *continuity* rather than raw detections -- most importantly the possession
state machine, which requires N consecutive frames of the ball inside a player's box
-- are unusable without this step. At 60fps a 0.2s possession window needs 12
consecutive frames, which raw detections never supply on real footage.

The original prototype handled this by carrying the last known ball box forward
indefinitely (`ball_bbox = last_ball_bbox` in `bed_pipeline/pipeline_players.py`).
This module offers that as `mode="hold"` but defaults to `mode="interpolate"`, which
is strictly better for an object in flight: a ball mid-arc is somewhere between its
last and next observed position, not frozen at the last one. Both modes are bounded
by `max_gap` -- the original's unbounded hold would keep a stale ball position alive
for many seconds, silently attributing possession from a position no longer real.
"""
from __future__ import annotations

from typing import List, Optional

from bed.common.detections import Detection


def interpolate_gaps(
    resolved: List[Optional[Detection]],
    max_gap: int = 15,
    mode: str = "interpolate",
) -> List[Optional[Detection]]:
    """Fill runs of `None` between two real detections, when the run is <= max_gap.

    Args:
        resolved: per-frame resolved detections (output of a `BallTracker`), with
            `None` for frames where the ball wasn't resolved.
        max_gap: longest run of missing frames to fill. Longer gaps are left as
            `None` -- they usually mean the ball genuinely left the scene (or a
            camera cut), and bridging them invents motion that never happened.
        mode: "interpolate" (linear between the bracketing detections) or "hold"
            (repeat the preceding detection, matching the original prototype).

    Returns:
        A new list of the same length; filled entries carry the interpolated box and
        an interpolated confidence. Leading/trailing `None` runs are never filled,
        since there's nothing to interpolate from on one side.
    """
    if mode not in ("interpolate", "hold"):
        raise ValueError(f"Unknown fill mode '{mode}'. Choices: interpolate | hold")

    out = list(resolved)
    known = [i for i, d in enumerate(out) if d is not None]
    if len(known) < 2:
        return out

    for start, end in zip(known, known[1:]):
        gap = end - start - 1
        if gap <= 0 or gap > max_gap:
            continue
        left, right = out[start], out[end]
        for offset in range(1, gap + 1):
            idx = start + offset
            if mode == "hold":
                out[idx] = Detection(
                    frame=idx, cls=left.cls,
                    x1=left.x1, y1=left.y1, x2=left.x2, y2=left.y2,
                    conf=left.conf,
                )
                continue
            t = offset / (end - start)
            out[idx] = Detection(
                frame=idx,
                cls=left.cls,
                x1=left.x1 * (1 - t) + right.x1 * t,
                y1=left.y1 * (1 - t) + right.y1 * t,
                x2=left.x2 * (1 - t) + right.x2 * t,
                y2=left.y2 * (1 - t) + right.y2 * t,
                conf=left.conf * (1 - t) + right.conf * t,
            )
    return out
