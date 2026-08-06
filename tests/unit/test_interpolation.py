import pytest

from bed.common.detections import Detection
from bed.tracking.interpolation import interpolate_gaps


def _det(frame, x, conf=0.8):
    return Detection(frame=frame, cls=0, x1=x, y1=x, x2=x + 10, y2=x + 10, conf=conf)


def test_fills_short_gap_linearly():
    resolved = [_det(0, 0), None, None, None, _det(4, 40)]
    out = interpolate_gaps(resolved, max_gap=5)
    assert [d is not None for d in out] == [True] * 5
    assert out[1].x1 == pytest.approx(10.0)
    assert out[2].x1 == pytest.approx(20.0)
    assert out[3].x1 == pytest.approx(30.0)


def test_leaves_gap_longer_than_max_gap_unfilled():
    resolved = [_det(0, 0), None, None, None, _det(4, 40)]
    out = interpolate_gaps(resolved, max_gap=2)
    assert out[1] is None and out[2] is None and out[3] is None
    # the real detections are untouched
    assert out[0] is not None and out[4] is not None


def test_hold_mode_repeats_previous_box():
    resolved = [_det(0, 0), None, None, _det(3, 30)]
    out = interpolate_gaps(resolved, max_gap=5, mode="hold")
    assert out[1].x1 == 0.0
    assert out[2].x1 == 0.0


def test_does_not_fill_leading_or_trailing_gaps():
    resolved = [None, _det(1, 10), _det(2, 20), None]
    out = interpolate_gaps(resolved, max_gap=5)
    assert out[0] is None
    assert out[-1] is None


def test_interpolated_confidence_is_between_neighbours():
    resolved = [_det(0, 0, conf=0.4), None, _det(2, 20, conf=0.8)]
    out = interpolate_gaps(resolved, max_gap=3)
    assert 0.4 < out[1].conf < 0.8


def test_handles_all_none_and_single_detection():
    assert interpolate_gaps([None, None, None]) == [None, None, None]
    single = [None, _det(1, 10), None]
    assert interpolate_gaps(single) == single


def test_rejects_unknown_mode():
    with pytest.raises(ValueError):
        interpolate_gaps([_det(0, 0), None, _det(2, 20)], mode="magic")


def test_interpolation_unblocks_possession_state_machine():
    """Regression test for the finding that motivated this module: raw detections
    with gaps never produce enough *consecutive* contained frames to reach
    POSSESSOR, but the same detections after gap-filling do."""
    from bed.possession.bbox_state_machine import PossessionStateMachine

    player = Detection(frame=0, cls=1, x1=0, y1=0, x2=100, y2=100, conf=0.9)
    ball = Detection(frame=0, cls=0, x1=48, y1=48, x2=52, y2=52, conf=0.9)
    # ball seen only on frames 0 and 4; frames 1-3 missing
    raw = [ball, None, None, None, ball]

    # needs 5 consecutive contained frames
    sm_raw = PossessionStateMachine(fps=10, possession_window=0.5)
    for b in raw:
        sm_raw.update(b, [player])
    assert sm_raw.state != sm_raw.POSSESSOR

    sm_filled = PossessionStateMachine(fps=10, possession_window=0.5)
    for b in interpolate_gaps(raw, max_gap=5):
        sm_filled.update(b, [player])
    assert sm_filled.state == sm_filled.POSSESSOR
