from bed.common.detections import Detection
from bed.possession.bbox_state_machine import PossessionStateMachine


def _ball(x=50, y=50):
    return Detection(frame=0, cls=0, x1=x - 2, y1=y - 2, x2=x + 2, y2=y + 2, conf=0.9)


def _player(x1, y1, x2, y2, conf=0.9):
    return Detection(frame=0, cls=1, x1=x1, y1=y1, x2=x2, y2=y2, conf=conf)


def test_promotes_to_possessor_after_window_of_continuous_containment():
    # fps=10, possession_window=0.3s -> needs 3 consecutive frames of containment
    sm = PossessionStateMachine(fps=10, possession_window=0.3, possession_lost_window=0.5)
    player = _player(0, 0, 100, 100)
    ball = _ball(50, 50)  # inside player's box

    assert sm.state == sm.NONE
    assert sm.update(ball, [player]) is None  # frame 1: NONE -> CANDIDATE (0 -> 1 contained frame counted below)
    assert sm.state == sm.CANDIDATE
    assert sm.update(ball, [player]) is None  # frame 2: still CANDIDATE (2 contained frames)
    result = sm.update(ball, [player])  # frame 3: 3 contained frames -> POSSESSOR
    assert sm.state == sm.POSSESSOR
    assert result is player


def test_never_becomes_candidate_when_ball_outside_every_player():
    sm = PossessionStateMachine(fps=10, possession_window=0.1)
    player = _player(0, 0, 10, 10)
    ball = _ball(500, 500)  # nowhere near the player
    for _ in range(5):
        assert sm.update(ball, [player]) is None
    assert sm.state == sm.NONE


def test_candidate_resets_to_none_if_ball_leaves_before_promotion():
    sm = PossessionStateMachine(fps=10, possession_window=1.0)  # needs 10 frames
    player = _player(0, 0, 100, 100)
    inside_ball = _ball(50, 50)
    outside_ball = _ball(500, 500)

    sm.update(inside_ball, [player])
    assert sm.state == sm.CANDIDATE
    sm.update(outside_ball, [player])
    assert sm.state == sm.NONE


def test_possessor_demoted_after_lost_window_of_ball_outside():
    # fps=10, possession_window=0.1 (1 frame to promote), possession_lost_window=0.2 (2 frames to demote)
    sm = PossessionStateMachine(fps=10, possession_window=0.1, possession_lost_window=0.2)
    player = _player(0, 0, 100, 100)
    inside_ball = _ball(50, 50)
    outside_ball = _ball(500, 500)

    sm.update(inside_ball, [player])
    assert sm.state == sm.POSSESSOR

    sm.update(outside_ball, [player])
    assert sm.state == sm.POSSESSOR  # 1st frame outside: not yet demoted
    sm.update(outside_ball, [player])
    assert sm.state == sm.NONE  # 2nd frame outside: demoted


def test_possessor_stays_possessor_when_ball_briefly_reenters():
    sm = PossessionStateMachine(fps=10, possession_window=0.1, possession_lost_window=0.3)
    player = _player(0, 0, 100, 100)
    inside_ball = _ball(50, 50)
    outside_ball = _ball(500, 500)

    sm.update(inside_ball, [player])
    assert sm.state == sm.POSSESSOR
    sm.update(outside_ball, [player])
    sm.update(inside_ball, [player])  # ball returns before the lost_window elapses
    assert sm.state == sm.POSSESSOR
    assert sm.pos_outside_count == 0


def test_possessor_identity_follows_iou_matched_box_across_frames():
    sm = PossessionStateMachine(fps=10, possession_window=0.1, possession_lost_window=0.5, track_iou_threshold=0.3)
    player_frame1 = _player(0, 0, 100, 100)
    ball = _ball(50, 50)
    sm.update(ball, [player_frame1])
    assert sm.state == sm.POSSESSOR

    # the same player moves slightly next frame (high IoU with previous box)
    player_frame2 = _player(5, 5, 105, 105)
    result = sm.update(_ball(55, 55), [player_frame2])
    assert result is player_frame2  # identity carried over via IoU match, not a fresh choice


def test_ambiguous_containment_prefers_smaller_box():
    # possession_window=0.5s @ fps=10 -> needs 5 frames, so a single update() call
    # leaves us observably in CANDIDATE rather than immediately promoting.
    sm = PossessionStateMachine(fps=10, possession_window=0.5)
    small_player = _player(40, 40, 60, 60)  # area 400
    big_player = _player(0, 0, 100, 100)  # area 10000, also contains the ball
    ball = _ball(50, 50)

    sm.update(ball, [big_player, small_player])
    assert sm.state == sm.CANDIDATE
    assert sm.cand_bbox is small_player
