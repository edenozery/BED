"""Possession spans: contiguous runs of frames where one player holds the ball.

The per-frame `PossessionTracker` protocol answers "who has the ball right now";
a span is the aggregated answer ("player X had it from frame 97 to 119"), which is
both the useful output for downstream analysis and the unit that the SAM/SAMURAI
mask refiners operate on (they track one object across a segment, not per frame).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from bed.common.detections import Detection

Bbox = Tuple[float, float, float, float]


@dataclass
class PossessionSpan:
    start_frame: int
    end_frame: int
    bbox: Bbox  # possessor box at the span's start, used to seed mask trackers
    #: optional per-frame refined boxes (populated by bed.possession.sam_refinement)
    refined_boxes: Dict[int, Bbox] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame + 1

    def box_at(self, frame_idx: int) -> Optional[Bbox]:
        """Refined box for a frame if one exists, else the span's seed box."""
        if frame_idx < self.start_frame or frame_idx > self.end_frame:
            return None
        return self.refined_boxes.get(frame_idx, self.bbox)

    def to_dict(self, fps: Optional[float] = None) -> dict:
        out = {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "bbox": list(self.bbox),
        }
        if self.refined_boxes:
            out["refined_boxes"] = {str(k): list(v) for k, v in sorted(self.refined_boxes.items())}
        if fps:
            out["start_time"] = self.start_frame / fps
            out["end_time"] = self.end_frame / fps
        return out


def spans_from_possessors(possessors: List[Optional[Detection]]) -> List[PossessionSpan]:
    """Collapse a per-frame possessor sequence into contiguous spans.

    A `None` entry ends the current span. Consecutive non-None frames are treated as
    one span -- the state machine only reports a possessor while it stays in the
    POSSESSOR state, so a break in the sequence already means possession was lost.
    """
    spans: List[PossessionSpan] = []
    current: Optional[PossessionSpan] = None

    for idx, possessor in enumerate(possessors):
        if possessor is not None:
            if current is None:
                current = PossessionSpan(start_frame=idx, end_frame=idx, bbox=possessor.bbox)
            else:
                current.end_frame = idx
        elif current is not None:
            spans.append(current)
            current = None

    if current is not None:
        spans.append(current)
    return spans
