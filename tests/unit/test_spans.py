import pytest

from bed.common.detections import Detection
from bed.possession.spans import PossessionSpan, spans_from_possessors


def _player(x1=0, y1=0, x2=10, y2=10):
    return Detection(frame=0, cls=1, x1=x1, y1=y1, x2=x2, y2=y2, conf=0.9)


def test_extracts_single_contiguous_span():
    possessors = [None, _player(), _player(), _player(), None]
    spans = spans_from_possessors(possessors)
    assert len(spans) == 1
    assert (spans[0].start_frame, spans[0].end_frame) == (1, 3)
    assert spans[0].num_frames == 3


def test_extracts_multiple_spans_split_by_none():
    possessors = [_player(), None, _player(), _player()]
    spans = spans_from_possessors(possessors)
    assert [(s.start_frame, s.end_frame) for s in spans] == [(0, 0), (2, 3)]


def test_span_open_at_end_is_closed():
    possessors = [None, _player(), _player()]
    spans = spans_from_possessors(possessors)
    assert len(spans) == 1
    assert (spans[0].start_frame, spans[0].end_frame) == (1, 2)


def test_no_possession_yields_no_spans():
    assert spans_from_possessors([None, None, None]) == []
    assert spans_from_possessors([]) == []


def test_span_seeds_bbox_from_first_frame_of_span():
    first = _player(0, 0, 10, 10)
    later = _player(50, 50, 60, 60)
    spans = spans_from_possessors([first, later])
    assert spans[0].bbox == first.bbox  # seed comes from the span's start, not its end


def test_box_at_prefers_refined_then_falls_back_to_seed():
    span = PossessionSpan(start_frame=5, end_frame=8, bbox=(0.0, 0.0, 10.0, 10.0))
    span.refined_boxes[6] = (1.0, 1.0, 9.0, 9.0)

    assert span.box_at(6) == (1.0, 1.0, 9.0, 9.0)  # refined
    assert span.box_at(7) == (0.0, 0.0, 10.0, 10.0)  # falls back to seed
    assert span.box_at(99) is None  # outside the span


def test_to_dict_includes_times_and_refined_boxes():
    span = PossessionSpan(start_frame=10, end_frame=19, bbox=(0.0, 0.0, 1.0, 1.0))
    span.refined_boxes[10] = (2.0, 2.0, 3.0, 3.0)
    d = span.to_dict(fps=10.0)

    assert d["start_time"] == pytest.approx(1.0)
    assert d["end_time"] == pytest.approx(1.9)
    assert d["refined_boxes"]["10"] == [2.0, 2.0, 3.0, 3.0]


def test_to_dict_omits_refined_boxes_when_absent():
    span = PossessionSpan(start_frame=0, end_frame=1, bbox=(0.0, 0.0, 1.0, 1.0))
    assert "refined_boxes" not in span.to_dict()
