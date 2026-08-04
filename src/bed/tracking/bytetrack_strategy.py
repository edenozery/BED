"""Lightweight greedy online tracker: resolves one ball per frame from per-frame
candidate detections using nearest-neighbor gating.

This fills the "cheap, online, no lookahead" role that the original prototype's
`basketball_tracking_linux/track_ball.py` filled by wrapping Ultralytics' built-in
ByteTrack/BoT-SORT trackers (`model.track(tracker="bytetrack.yaml")`). That approach
runs the tracker association step *inside* Ultralytics' own detection loop, which
doesn't compose with this package's separated Detector-then-Tracker design (a
detector produces per-frame candidates first; a tracker resolves them afterward).
This strategy reproduces the same greedy nearest-match-per-frame idea on top of
already-computed candidate detections instead of re-running detection internally.
"""
from __future__ import annotations

from typing import List, Optional

from bed.common.detections import Detection
from bed.common.geometry import distance


class ByteTrackStrategy:
    """Pick, for each frame, the candidate closest to the previous frame's resolved
    position (within `max_distance` pixels); otherwise fall back to the
    highest-confidence candidate. No lookahead, no smoothing -- cheapest strategy."""

    def __init__(self, max_distance: float = 100.0, min_conf: float = 0.2):
        self.max_distance = max_distance
        self.min_conf = min_conf

    def track(self, detections_by_frame: List[List[Detection]], **kwargs) -> List[Optional[Detection]]:
        resolved: List[Optional[Detection]] = []
        last: Optional[Detection] = None
        for candidates in detections_by_frame:
            candidates = [d for d in candidates if d.conf >= self.min_conf]
            if not candidates:
                resolved.append(None)
                continue
            if last is None:
                chosen = max(candidates, key=lambda d: d.conf)
            else:
                nearby = [d for d in candidates if distance(d.center, last.center) <= self.max_distance]
                chosen = max(nearby, key=lambda d: d.conf) if nearby else max(candidates, key=lambda d: d.conf)
            resolved.append(chosen)
            last = chosen
        return resolved
