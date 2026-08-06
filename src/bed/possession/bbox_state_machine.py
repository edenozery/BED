"""Bbox-overlap possession state machine: NONE -> CANDIDATE -> POSSESSOR.

Ported from `bed_pipeline/pipeline_players.py`'s possession logic inside `main()`
-- which existed as two nearly-identical ~150-line copies (one for the "replay
precomputed detection logs" code path, one for the "live YOLO tracking" code path,
using a separately-named `state_y` variable but otherwise the same transitions).
This port extracts the state machine into one reusable class, decoupled from where
the ball/player detections come from, eliminating that duplication -- the caller
is responsible for detection, this class only tracks possession given detections.

A player becomes CANDIDATE once the ball's center falls inside their box, is
promoted to POSSESSOR after `possession_window` seconds of continuous containment,
and demoted back to NONE after `possession_lost_window` seconds of the ball being
outside their box. Possessor identity across frames (once a player IS the
possessor) is maintained via greedy IoU matching -- this is what the SAM/SAMURAI
refinement in Phase 3b exists to improve on, since IoU matching alone can jump to
the wrong player during occlusion/screens.
"""
from __future__ import annotations

from typing import List, Optional

from bed.common.detections import Detection
from bed.common.geometry import contains_point, iou


def _match_by_iou(prev: Optional[Detection], candidates: List[Detection], iou_thresh: float) -> Optional[Detection]:
    if prev is None or not candidates:
        return None
    best, best_iou = None, -1.0
    for d in candidates:
        score = iou(prev.bbox, d.bbox)
        if score > best_iou:
            best_iou, best = score, d
    return best if best is not None and best_iou >= iou_thresh else None


def _choose_best_containing_player(ball: Detection, players: List[Detection]) -> Optional[Detection]:
    """When several player boxes all contain the ball's center (e.g. a scrum under
    the rim), prefer the smallest box -- a tighter box is less likely to be a
    bystander merely overlapping the ball by coincidence."""
    candidates = [p for p in players if contains_point(p.bbox, ball.center)]
    if not candidates:
        return None
    return min(candidates, key=lambda p: (p.x2 - p.x1) * (p.y2 - p.y1))


class PossessionStateMachine:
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

    def update(self, ball: Optional[Detection], players: List[Detection]) -> Optional[Detection]:
        if self.state == self.POSSESSOR:
            return self._update_possessor(ball, players)
        return self._update_none_or_candidate(ball, players)

    def _update_possessor(self, ball: Optional[Detection], players: List[Detection]) -> Optional[Detection]:
        if players:
            matched = _match_by_iou(self.pos_bbox, players, self.track_iou_threshold)
            if matched is not None:
                self.pos_bbox = matched

        if ball is not None and self.pos_bbox is not None:
            if contains_point(self.pos_bbox.bbox, ball.center):
                self.pos_outside_count = 0
            else:
                self.pos_outside_count += 1
                if self.pos_outside_count >= self.possession_lost_needed:
                    self.state = self.NONE
                    self.pos_bbox = None
                    self.pos_outside_count = 0

        return self.pos_bbox

    def _update_none_or_candidate(self, ball: Optional[Detection], players: List[Detection]) -> Optional[Detection]:
        if ball is None:
            return self.pos_bbox if self.state == self.POSSESSOR else None

        if self.state == self.CANDIDATE and players:
            matched = _match_by_iou(self.cand_bbox, players, self.track_iou_threshold)
            if matched is not None:
                self.cand_bbox = matched
            else:
                self.state, self.cand_bbox, self.cand_inside_count = self.NONE, None, 0

        if self.state == self.NONE:
            chosen = _choose_best_containing_player(ball, players)
            if chosen is not None:
                self.state, self.cand_bbox, self.cand_inside_count = self.CANDIDATE, chosen, 0

        if self.state == self.CANDIDATE and self.cand_bbox is not None:
            if contains_point(self.cand_bbox.bbox, ball.center):
                self.cand_inside_count += 1
                if self.cand_inside_count >= self.possession_frames_needed:
                    self.state = self.POSSESSOR
                    self.pos_bbox = self.cand_bbox
                    self.pos_outside_count = 0
                    self.cand_bbox, self.cand_inside_count = None, 0
            else:
                self.state, self.cand_bbox, self.cand_inside_count = self.NONE, None, 0

        return self.pos_bbox if self.state == self.POSSESSOR else None
