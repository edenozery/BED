import numpy as np
import pytest

from bed.common.detections import Detection
from bed.evaluation.ball_tracks import (
    BallAnnotation,
    evaluate_tracking,
    read_annotations,
    write_annotations,
)


def _pred(frame, x, y):
    return Detection(frame=frame, cls=0, x1=x - 5, y1=y - 5, x2=x + 5, y2=y + 5, conf=0.9)


def _visible(frame, x, y, radius=10.0):
    return BallAnnotation(frame=frame, visible=True, cx=x, cy=y, radius=radius)


def _absent(frame):
    return BallAnnotation(frame=frame, visible=False)


# ---- annotation I/O --------------------------------------------------------


def test_annotation_round_trip(tmp_path):
    annotations = [_visible(0, 10.0, 20.0), _absent(1), _visible(2, 30.0, 40.0, radius=6.0)]
    path = tmp_path / "gt.jsonl"
    write_annotations(annotations, path)
    loaded = read_annotations(path)

    assert len(loaded) == 3
    assert loaded[0].center == (10.0, 20.0)
    assert loaded[1].visible is False
    assert loaded[1].center is None
    assert loaded[2].radius == 6.0


def test_annotations_are_written_in_frame_order(tmp_path):
    path = tmp_path / "gt.jsonl"
    write_annotations([_visible(5, 1.0, 1.0), _visible(0, 2.0, 2.0)], path)
    assert [a.frame for a in read_annotations(path)] == [0, 5]


# ---- metrics ---------------------------------------------------------------


def test_perfect_tracker_scores_perfectly():
    annotations = [_visible(0, 100.0, 100.0), _visible(1, 110.0, 100.0)]
    predictions = [_pred(0, 100, 100), _pred(1, 110, 100)]

    m = evaluate_tracking(predictions, annotations)
    assert m.accuracy == 1.0
    assert m.recall == 1.0
    assert m.median_error_px == pytest.approx(0.0)


def test_tolerance_scales_with_ball_radius():
    """A fixed pixel threshold is far harsher on small/distant balls, so tolerance
    defaults to a multiple of the annotated radius."""
    annotations = [_visible(0, 100.0, 100.0, radius=10.0)]
    predictions = [_pred(0, 115, 100)]  # 15px off

    assert evaluate_tracking(predictions, annotations, tolerance_radii=2.0).accuracy == 1.0  # tol 20
    assert evaluate_tracking(predictions, annotations, tolerance_radii=1.0).accuracy == 0.0  # tol 10


def test_explicit_pixel_tolerance_overrides_radius():
    annotations = [_visible(0, 0.0, 0.0, radius=100.0)]
    predictions = [_pred(0, 30, 0)]
    assert evaluate_tracking(predictions, annotations, tolerance_px=10.0).accuracy == 0.0


def test_missing_the_ball_costs_recall_and_accuracy_but_not_false_positives():
    annotations = [_visible(0, 10.0, 10.0), _visible(1, 20.0, 20.0)]
    predictions = [_pred(0, 10, 10), None]

    m = evaluate_tracking(predictions, annotations)
    assert m.recall == 0.5
    assert m.accuracy == 0.5
    assert m.false_positive_rate == 0.0  # no invisible frames to be wrong about


def test_hallucinating_on_invisible_frames_is_counted_separately():
    """A tracker that always guesses would look perfect on recall; the false-positive
    rate over genuinely-invisible frames is what catches it."""
    annotations = [_absent(0), _absent(1), _visible(2, 5.0, 5.0)]
    predictions = [_pred(0, 1, 1), None, _pred(2, 5, 5)]

    m = evaluate_tracking(predictions, annotations)
    assert m.invisible_frames == 2
    assert m.false_positive_rate == 0.5
    assert m.accuracy == 1.0  # unaffected -- it did get the visible frame right


def test_reporting_nothing_on_invisible_frames_is_correct_not_penalized():
    annotations = [_absent(0), _absent(1)]
    m = evaluate_tracking([None, None], annotations)
    assert m.false_positive_rate == 0.0
    assert m.visible_frames == 0
    assert m.accuracy == 0.0  # no visible frames -> undefined, reported as 0


def test_error_percentiles_use_only_reported_visible_frames():
    annotations = [_visible(0, 0.0, 0.0), _visible(1, 0.0, 0.0), _visible(2, 0.0, 0.0)]
    predictions = [_pred(0, 3, 4), None, _pred(2, 6, 8)]  # errors 5 and 10; frame 1 skipped

    m = evaluate_tracking(predictions, annotations)
    assert m.median_error_px == pytest.approx(7.5)
    assert m.mean_error_px == pytest.approx(7.5)


def test_predictions_shorter_than_annotations_are_tolerated():
    annotations = [_visible(0, 1.0, 1.0), _visible(9, 1.0, 1.0)]
    m = evaluate_tracking([_pred(0, 1, 1)], annotations)
    assert m.frames_evaluated == 1  # frame 9 has no prediction slot, so it's skipped


def test_no_annotations_yields_empty_metrics():
    m = evaluate_tracking([_pred(0, 1, 1)], [])
    assert m.frames_evaluated == 0
    assert np.isnan(m.median_error_px)
