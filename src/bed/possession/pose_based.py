"""Pose-based possession: decided by wrist proximity rather than bbox overlap.

Refactored (not straight-ported) from `bed_pose_pipeline/pipeline_players.py`, whose
`main()` carried two ~145-line copies of this logic differing only in variable
suffixes. Everything structural now lives in `bed.possession.state_machine`; this
module supplies the three pose-specific predicates.

Why it can beat bbox overlap: a player's bounding box covers a lot of area they
aren't touching, so a ball merely passing *in front of* a defender reads as
possession. A wrist within a few dozen pixels of the ball is a much closer proxy
for actually holding it.

Two deliberate differences from the original, both documented below:

1. **Gaining and keeping possession use different predicates.** The original
   promotes on hand-near-ball but retains on ball-center-to-possessor-center
   distance, which is looser -- a player who has gathered the ball may drop their
   hands, and demanding continuous wrist proximity would flicker. That asymmetry is
   preserved via `_possessor_holds_ball`.
2. **SAMURAI is not driven from inside this state machine.** The original starts a
   SAMURAI generator on entering CANDIDATE and runs pose on the tracked mask box
   every frame, which welds tracking, segmentation and possession into one
   stateful loop that can't be tested or reused independently. Here the state
   machine consumes whatever player boxes it's given, and mask refinement is a
   separate pass over the resulting spans (`bed.possession.sam_refinement`). The
   original already ran pose on plain detector boxes in its NONE state, so this
   isn't a new code path -- just the only one.

Practical note on `possession_window`: because a wrist-proximity trigger is much
stricter than bbox containment, this strategy starts its promotion counter later
than `bbox_state_machine` does, and the counter only advances on frames where the
ball is actually resolved. On sparse footage the two compound -- during the reorg,
the sample clip resolved the ball in 16/120 frames, so the default 0.2 s window
(12 frames at 60 fps) was unreachable here while `bbox_state_machine` still
promoted. If this strategy reports no possession where the bbox one does, check the
resolved-ball count and `bed.tracking.interpolation`'s `max_gap` before assuming
the pose model is at fault.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from bed.common.detections import Detection
from bed.detection.pose import DEFAULT_KEYPOINT_CONF, WRIST_INDICES, visible_keypoint
from bed.possession.state_machine import BasePossessionStateMachine, match_by_iou

Keypoints = np.ndarray  # (17, 3) [x, y, conf]


def wrist_distance_to_ball(
    ball: Detection,
    keypoints: Keypoints,
    conf_threshold: float = DEFAULT_KEYPOINT_CONF,
) -> Optional[float]:
    """Distance from the ball's center to the nearer visible wrist, or None."""
    bx, by = ball.center
    distances = []
    for idx in WRIST_INDICES:
        point = visible_keypoint(keypoints, idx, conf_threshold)
        if point is not None:
            distances.append(float(np.hypot(point[0] - bx, point[1] - by)))
    return min(distances) if distances else None


def hand_near_ball(
    ball: Detection,
    keypoints: Keypoints,
    max_distance: float,
    conf_threshold: float = DEFAULT_KEYPOINT_CONF,
) -> bool:
    distance = wrist_distance_to_ball(ball, keypoints, conf_threshold)
    return distance is not None and distance <= max_distance


class PoseBasedPossession(BasePossessionStateMachine):
    """Possession state machine driven by hand keypoints.

    `update()` takes an extra `pose_results` context argument: the
    `(player_detection, keypoints)` pairs produced by
    `bed.detection.pose.PoseDetector.detect_for_players` for the current frame.
    """

    def __init__(
        self,
        fps: float,
        possession_window: float = 0.2,
        possession_lost_window: float = 0.5,
        track_iou_threshold: float = 0.3,
        hand_ball_distance: float = 80.0,
        possession_lost_distance: float = 250.0,
        keypoint_conf: float = DEFAULT_KEYPOINT_CONF,
    ):
        super().__init__(
            fps=fps,
            possession_window=possession_window,
            possession_lost_window=possession_lost_window,
            track_iou_threshold=track_iou_threshold,
        )
        self.hand_ball_distance = hand_ball_distance
        self.possession_lost_distance = possession_lost_distance
        self.keypoint_conf = keypoint_conf

    @staticmethod
    def _keypoints_for(
        player: Detection,
        pose_results: List[Tuple[Detection, Keypoints]],
        iou_thresh: float = 0.1,
    ) -> Optional[Keypoints]:
        """Find the pose belonging to `player`, associating by IoU.

        Pose is detected per-crop, so its box won't be bit-identical to the player
        detection it came from; the original used a deliberately loose 0.1 IoU here.
        """
        if not pose_results:
            return None
        pose_boxes = [pose_player for pose_player, _ in pose_results]
        matched = match_by_iou(player, pose_boxes, iou_thresh)
        if matched is None:
            return None
        for pose_player, keypoints in pose_results:
            if pose_player is matched:
                return keypoints
        return None

    def _select_candidate(
        self,
        ball: Detection,
        players: List[Detection],
        pose_results: Optional[List[Tuple[Detection, Keypoints]]] = None,
        **context,
    ) -> Optional[Detection]:
        """The player whose wrist is closest to the ball, within `hand_ball_distance`."""
        if not pose_results:
            return None
        best_player, best_distance = None, float("inf")
        for player, keypoints in pose_results:
            distance = wrist_distance_to_ball(ball, keypoints, self.keypoint_conf)
            if distance is None or distance > self.hand_ball_distance:
                continue
            if distance < best_distance:
                best_distance, best_player = distance, player
        return best_player

    def _candidate_holds_ball(
        self,
        ball: Detection,
        candidate: Detection,
        pose_results: Optional[List[Tuple[Detection, Keypoints]]] = None,
        **context,
    ) -> bool:
        keypoints = self._keypoints_for(candidate, pose_results or [])
        if keypoints is None:
            return False
        return hand_near_ball(ball, keypoints, self.hand_ball_distance, self.keypoint_conf)

    def _possessor_holds_ball(
        self,
        ball: Detection,
        possessor: Detection,
        **context,
    ) -> bool:
        """Looser than the promotion test -- see this module's docstring, point 1."""
        bx, by = ball.center
        px, py = possessor.center
        return float(np.hypot(bx - px, by - py)) <= self.possession_lost_distance
