"""Shared NONE -> CANDIDATE -> POSSESSOR skeleton for possession strategies.

Both possession strategies in the original prototype implement the same state
machine and differ only in two predicates: *which* player looks like they have the
ball, and *whether* they still have it. In the prototype that shared structure was
copy-pasted four times (twice in `bed_pipeline/pipeline_players.py` and twice more
in `bed_pose_pipeline/pipeline_players.py`, once per input path in each, with
`_y`-suffixed variable names in the second copy). This class holds the skeleton
once; subclasses supply the predicates.

The transitions, preserved exactly from the prototype:

- **NONE**: pick a candidate via `_select_candidate`. Any candidate -> CANDIDATE.
- **CANDIDATE**: re-associate the candidate box across frames by IoU. Each frame
  `_candidate_holds_ball` is true, increment; reaching `possession_window` seconds'
  worth of frames -> POSSESSOR. Any frame it's false -> straight back to NONE (the
  counter demands *consecutive* frames).
- **POSSESSOR**: re-associate by IoU. Frames where `_possessor_holds_ball` is false
  accumulate; reaching `possession_lost_window` seconds' worth -> NONE. Unlike the
  CANDIDATE counter, this one resets on any frame the possessor does hold the ball,
  so a brief occlusion doesn't drop possession.
"""
from __future__ import annotations

from typing import List, Optional

from bed.common.detections import Detection
from bed.common.geometry import iou


def match_by_iou(prev: Optional[Detection], candidates: List[Detection], iou_thresh: float) -> Optional[Detection]:
    """Greedy best-IoU re-association of a tracked box against this frame's detections."""
    if prev is None or not candidates:
        return None
    best, best_iou = None, -1.0
    for d in candidates:
        score = iou(prev.bbox, d.bbox)
        if score > best_iou:
            best_iou, best = score, d
    return best if best is not None and best_iou >= iou_thresh else None


class BasePossessionStateMachine:
    NONE, CANDIDATE, POSSESSOR = "NONE", "CANDIDATE", "POSSESSOR"

    def __init__(
        self,
        fps: float,
        possession_window: float = 0.2,
        possession_lost_window: float = 0.5,
        track_iou_threshold: float = 0.3,
    ):
        self.possession_frames_needed = max(1, round(possession_window * fps))
        self.possession_lost_needed = max(1, round(possession_lost_window * fps))
        self.track_iou_threshold = track_iou_threshold

        self.state = self.NONE
        self.cand_bbox: Optional[Detection] = None
        self.cand_inside_count = 0
        self.pos_bbox: Optional[Detection] = None
        self.pos_outside_count = 0

    # ---- hooks for subclasses -------------------------------------------------

    def _select_candidate(self, ball: Detection, players: List[Detection], **context) -> Optional[Detection]:
        raise NotImplementedError

    def _candidate_holds_ball(self, ball: Detection, candidate: Detection, **context) -> bool:
        raise NotImplementedError

    def _possessor_holds_ball(self, ball: Detection, possessor: Detection, **context) -> bool:
        """Defaults to the same predicate used for candidates; override when gaining
        and keeping possession are judged differently (the pose strategy does)."""
        return self._candidate_holds_ball(ball, possessor, **context)

    # ---- shared skeleton ------------------------------------------------------

    def update(self, ball: Optional[Detection], players: List[Detection], **context) -> Optional[Detection]:
        if self.state == self.POSSESSOR:
            return self._update_possessor(ball, players, **context)
        return self._update_none_or_candidate(ball, players, **context)

    def _update_possessor(self, ball: Optional[Detection], players: List[Detection], **context) -> Optional[Detection]:
        if players:
            matched = match_by_iou(self.pos_bbox, players, self.track_iou_threshold)
            if matched is not None:
                self.pos_bbox = matched

        if ball is not None and self.pos_bbox is not None:
            if self._possessor_holds_ball(ball, self.pos_bbox, **context):
                self.pos_outside_count = 0
            else:
                self.pos_outside_count += 1
                if self.pos_outside_count >= self.possession_lost_needed:
                    self._reset_possessor()

        return self.pos_bbox

    def _update_none_or_candidate(
        self, ball: Optional[Detection], players: List[Detection], **context
    ) -> Optional[Detection]:
        if ball is None:
            return self.pos_bbox if self.state == self.POSSESSOR else None

        if self.state == self.CANDIDATE and players:
            matched = match_by_iou(self.cand_bbox, players, self.track_iou_threshold)
            if matched is not None:
                self.cand_bbox = matched
            else:
                self._reset_candidate()

        if self.state == self.NONE:
            chosen = self._select_candidate(ball, players, **context)
            if chosen is not None:
                self.state, self.cand_bbox, self.cand_inside_count = self.CANDIDATE, chosen, 0

        if self.state == self.CANDIDATE and self.cand_bbox is not None:
            if self._candidate_holds_ball(ball, self.cand_bbox, **context):
                self.cand_inside_count += 1
                if self.cand_inside_count >= self.possession_frames_needed:
                    self.state = self.POSSESSOR
                    self.pos_bbox = self.cand_bbox
                    self.pos_outside_count = 0
                    self.cand_bbox, self.cand_inside_count = None, 0
            else:
                self._reset_candidate()

        return self.pos_bbox if self.state == self.POSSESSOR else None

    def _reset_candidate(self) -> None:
        self.state, self.cand_bbox, self.cand_inside_count = self.NONE, None, 0

    def _reset_possessor(self) -> None:
        self.state, self.pos_bbox, self.pos_outside_count = self.NONE, None, 0
