"""Bbox-overlap possession: the ball's center falling inside a player's box.

Ported from `bed_pipeline/pipeline_players.py`. The state-machine skeleton lives in
`bed.possession.state_machine`; this module supplies only the two predicates that
make it "bbox-overlap" -- see `pose_based.py` for the same skeleton driven by hand
keypoints instead.

Possessor identity across frames rests on greedy IoU matching, which can jump to
the wrong player during screens and occlusion. `bed.possession.sam_refinement`
exists to tighten those boxes with segmentation masks afterwards.
"""
from __future__ import annotations

from typing import List, Optional

from bed.common.detections import Detection
from bed.common.geometry import contains_point
from bed.possession.state_machine import BasePossessionStateMachine


class PossessionStateMachine(BasePossessionStateMachine):
    def _select_candidate(self, ball: Detection, players: List[Detection], **context) -> Optional[Detection]:
        """Smallest player box containing the ball's center.

        When several boxes contain it (a scrum under the rim), the tightest one is
        least likely to be a bystander overlapping the ball by coincidence.
        """
        containing = [p for p in players if contains_point(p.bbox, ball.center)]
        if not containing:
            return None
        return min(containing, key=lambda p: (p.x2 - p.x1) * (p.y2 - p.y1))

    def _candidate_holds_ball(self, ball: Detection, candidate: Detection, **context) -> bool:
        return contains_point(candidate.bbox, ball.center)
