"""Take the highest-confidence detection per frame; no association at all.

This is the baseline that, measured against 330 hand-labeled frames, beat every
frame-to-frame association strategy in the project:

    raw + SAMURAI-fill        0.951 accuracy   p90 12.6px
    bytetrack + SAMURAI-fill  0.948            p90 14.5
    raw detections alone      0.805            p90  5.4
    bytetrack alone           0.779
    offline_dp alone          0.746
    windowed_dp alone         0.326

Association only helps when a frame contains several plausible candidates and the
right one must be chosen by history. In this footage the detector is accurate enough
(F1 0.906) that the highest-confidence candidate is nearly always correct, so the
association layer had little to gain and measurably did harm -- it can override a
correct high-confidence detection with a wrong one that better fits the track.

What actually matters is filling the frames where the detector found *nothing*; see
`bed.tracking.samurai_bridge` and `bed.tracking.interpolation`.
"""
from __future__ import annotations

from typing import List, Optional

from bed.common.detections import Detection


class RawDetectionStrategy:
    """Per-frame argmax over detection confidence."""

    def __init__(self, min_conf: float = 0.0):
        self.min_conf = min_conf

    def track(self, detections_by_frame: List[List[Detection]], **kwargs) -> List[Optional[Detection]]:
        resolved: List[Optional[Detection]] = []
        for candidates in detections_by_frame:
            usable = [d for d in candidates if d.conf >= self.min_conf]
            resolved.append(max(usable, key=lambda d: d.conf) if usable else None)
        return resolved
