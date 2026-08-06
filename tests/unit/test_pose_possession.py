import numpy as np
import pytest

from bed.common.detections import Detection
from bed.detection.pose import LEFT_WRIST, NUM_KEYPOINTS, RIGHT_WRIST, visible_keypoint
from bed.possession.factory import select_strategy
from bed.possession.pose_based import PoseBasedPossession, hand_near_ball, wrist_distance_to_ball


def _keypoints(left_wrist=None, right_wrist=None, conf=0.9):
    """(17, 3) keypoint array with everything invisible except the given wrists."""
    kpts = np.zeros((NUM_KEYPOINTS, 3), dtype=np.float32)
    if left_wrist is not None:
        kpts[LEFT_WRIST] = [left_wrist[0], left_wrist[1], conf]
    if right_wrist is not None:
        kpts[RIGHT_WRIST] = [right_wrist[0], right_wrist[1], conf]
    return kpts


def _ball(x=100.0, y=100.0):
    return Detection(frame=0, cls=0, x1=x - 2, y1=y - 2, x2=x + 2, y2=y + 2, conf=0.9)


def _player(x1, y1, x2, y2):
    return Detection(frame=0, cls=1, x1=x1, y1=y1, x2=x2, y2=y2, conf=0.9)


def test_wrist_distance_uses_nearest_visible_wrist():
    ball = _ball(100, 100)
    kpts = _keypoints(left_wrist=(150, 100), right_wrist=(110, 100))
    assert wrist_distance_to_ball(ball, kpts) == pytest.approx(10.0)


def test_wrist_distance_ignores_low_confidence_keypoints():
    ball = _ball(100, 100)
    kpts = _keypoints(left_wrist=(105, 100), conf=0.01)  # very close but not visible
    assert wrist_distance_to_ball(ball, kpts) is None
    assert not hand_near_ball(ball, kpts, max_distance=50)


def test_wrist_distance_none_when_no_wrists_visible():
    assert wrist_distance_to_ball(_ball(), _keypoints()) is None


def test_visible_keypoint_respects_threshold():
    kpts = _keypoints(left_wrist=(5, 6), conf=0.5)
    assert visible_keypoint(kpts, LEFT_WRIST, conf_threshold=0.25) == (5.0, 6.0)
    assert visible_keypoint(kpts, LEFT_WRIST, conf_threshold=0.75) is None
    assert visible_keypoint(kpts, RIGHT_WRIST, conf_threshold=0.25) is None


def test_candidate_is_player_with_nearest_wrist():
    sm = PoseBasedPossession(fps=10, possession_window=0.5, hand_ball_distance=60)
    ball = _ball(100, 100)
    near = _player(80, 80, 120, 200)
    far = _player(300, 80, 340, 200)
    pose_results = [
        (far, _keypoints(left_wrist=(140, 100))),   # 40px away
        (near, _keypoints(left_wrist=(110, 100))),  # 10px away -- should win
    ]

    sm.update(ball, [near, far], pose_results=pose_results)
    assert sm.state == sm.CANDIDATE
    assert sm.cand_bbox is near


def test_no_candidate_when_all_wrists_too_far():
    sm = PoseBasedPossession(fps=10, possession_window=0.1, hand_ball_distance=20)
    ball = _ball(100, 100)
    player = _player(80, 80, 120, 200)
    pose_results = [(player, _keypoints(left_wrist=(300, 300)))]

    sm.update(ball, [player], pose_results=pose_results)
    assert sm.state == sm.NONE


def test_bbox_overlap_alone_does_not_grant_possession():
    """The point of the pose strategy: a ball inside a player's box but nowhere near
    their hands is not possession."""
    sm = PoseBasedPossession(fps=10, possession_window=0.1, hand_ball_distance=30)
    player = _player(0, 0, 200, 200)
    ball = _ball(100, 100)  # squarely inside the box
    pose_results = [(player, _keypoints(left_wrist=(10, 190)))]  # hands far from ball

    sm.update(ball, [player], pose_results=pose_results)
    assert sm.state == sm.NONE


def test_promotes_to_possessor_after_window():
    sm = PoseBasedPossession(fps=10, possession_window=0.3, hand_ball_distance=50)
    ball = _ball(100, 100)
    player = _player(80, 80, 120, 200)
    pose_results = [(player, _keypoints(left_wrist=(105, 100)))]

    assert sm.update(ball, [player], pose_results=pose_results) is None
    assert sm.update(ball, [player], pose_results=pose_results) is None
    result = sm.update(ball, [player], pose_results=pose_results)
    assert sm.state == sm.POSSESSOR
    assert result is player


def test_possessor_retained_by_center_distance_not_wrist():
    """Retention is deliberately looser than promotion -- a player who has gathered
    the ball may lower their hands without losing it."""
    sm = PoseBasedPossession(
        fps=10, possession_window=0.1, possession_lost_window=0.3,
        hand_ball_distance=30, possession_lost_distance=200,
    )
    player = _player(80, 80, 120, 200)
    ball = _ball(100, 100)
    sm.update(ball, [player], pose_results=[(player, _keypoints(left_wrist=(105, 100)))])
    assert sm.state == sm.POSSESSOR

    # hands now far from the ball, but the ball is still close to the player's center
    no_hands = [(player, _keypoints(left_wrist=(1000, 1000)))]
    for _ in range(5):
        sm.update(ball, [player], pose_results=no_hands)
    assert sm.state == sm.POSSESSOR


def test_possessor_lost_when_ball_leaves_reach():
    sm = PoseBasedPossession(
        fps=10, possession_window=0.1, possession_lost_window=0.2,
        hand_ball_distance=30, possession_lost_distance=100,
    )
    player = _player(80, 80, 120, 200)
    sm.update(_ball(100, 100), [player], pose_results=[(player, _keypoints(left_wrist=(105, 100)))])
    assert sm.state == sm.POSSESSOR

    far_ball = _ball(900, 900)
    sm.update(far_ball, [player], pose_results=[])
    assert sm.state == sm.POSSESSOR  # 1 frame out of reach: not yet
    sm.update(far_ball, [player], pose_results=[])
    assert sm.state == sm.NONE


def test_factory_exposes_pose_strategy():
    tracker = select_strategy("pose_based", fps=30)
    assert isinstance(tracker, PoseBasedPossession)


def test_missing_pose_results_never_grants_possession():
    sm = PoseBasedPossession(fps=10, possession_window=0.1)
    player = _player(0, 0, 100, 100)
    for _ in range(5):
        sm.update(_ball(50, 50), [player])  # no pose_results passed at all
    assert sm.state == sm.NONE
