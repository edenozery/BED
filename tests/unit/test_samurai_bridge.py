"""Tests for SAMURAI gap-bridging.

The SAM2 backend itself is verified manually against real footage (it needs a
multi-GB checkpoint and seconds per gap); these cover the gap-selection and
fallback logic around it, which is where the correctness risk actually lives.
"""
import pytest

from bed.common.detections import Detection
from bed.tracking.samurai_bridge import _find_gaps, bridge_gaps_with_samurai


def _det(frame, x=100.0):
    return Detection(frame=frame, cls=0, x1=x, y1=x, x2=x + 30, y2=x + 30, conf=0.8)


# ---- gap selection ---------------------------------------------------------


def test_finds_a_bracketed_gap():
    resolved = [_det(0), None, None, _det(3)]
    assert _find_gaps(resolved, max_gap=5) == [(0, 1, 2)]


def test_ignores_gaps_longer_than_max_gap():
    resolved = [_det(0), None, None, None, _det(4)]
    assert _find_gaps(resolved, max_gap=2) == []


def test_ignores_leading_and_trailing_runs():
    """Nothing to seed from on one side, so these are extrapolation, not bridging."""
    resolved = [None, _det(1), _det(2), None]
    assert _find_gaps(resolved, max_gap=5) == []


def test_finds_multiple_gaps():
    resolved = [_det(0), None, _det(2), None, None, _det(5)]
    assert _find_gaps(resolved, max_gap=5) == [(0, 1, 1), (2, 3, 4)]


def test_no_gaps_in_a_dense_trajectory():
    assert _find_gaps([_det(0), _det(1), _det(2)], max_gap=5) == []


# ---- bridging behaviour ----------------------------------------------------


class _FakeTracker:
    """Stands in for SamuraiTracker; returns boxes keyed by offset from the seed."""

    def __init__(self, boxes=None, raises=False):
        self.boxes = boxes or {}
        self.raises = raises
        self.calls = 0

    def track(self, video_path, init_bbox, init_frame_idx=0, max_frames=None):
        self.calls += 1
        if self.raises:
            raise RuntimeError("tracker exploded")
        return self.boxes


def test_bridged_frames_carry_the_tracked_box(monkeypatch, tmp_path):
    resolved = [_det(0), None, None, _det(3)]
    tracker = _FakeTracker({1: (10.0, 20.0, 40.0, 50.0), 2: (11.0, 21.0, 41.0, 51.0)})
    monkeypatch.setattr("bed.tracking.samurai_bridge._track_gap",
                        lambda *a, **k: tracker.track(None, None))

    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=5,
                                   min_samurai_gap=1, tracker=tracker)

    assert out[1] is not None and out[1].bbox == (10.0, 20.0, 40.0, 50.0)
    assert out[2] is not None and out[2].bbox == (11.0, 21.0, 41.0, 51.0)
    assert out[1].frame == 1  # frame index is the absolute frame, not the offset


def test_real_detections_are_never_overwritten(monkeypatch, tmp_path):
    resolved = [_det(0, x=1.0), None, _det(2, x=2.0)]
    tracker = _FakeTracker({1: (9.0, 9.0, 39.0, 39.0)})
    monkeypatch.setattr("bed.tracking.samurai_bridge._track_gap", lambda *a, **k: tracker.boxes)

    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=5, tracker=tracker)

    assert out[0].x1 == 1.0
    assert out[2].x1 == 2.0


def test_falls_back_to_interpolation_when_the_tracker_fails(monkeypatch, tmp_path):
    """A failing gap must not be left as a hole -- this has to be no worse than the
    interpolation baseline it replaces."""
    resolved = [_det(0, x=0.0), None, _det(2, x=100.0)]
    tracker = _FakeTracker(raises=True)

    def boom(*a, **k):
        raise RuntimeError("tracker exploded")

    monkeypatch.setattr("bed.tracking.samurai_bridge._track_gap", boom)
    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=5, tracker=tracker)

    assert out[1] is not None                      # filled, not dropped
    assert 0.0 < out[1].x1 < 100.0                 # linearly between the neighbours


def test_gap_left_empty_when_fallback_disabled(monkeypatch, tmp_path):
    resolved = [_det(0), None, _det(2)]

    def boom(*a, **k):
        raise RuntimeError("nope")

    monkeypatch.setattr("bed.tracking.samurai_bridge._track_gap", boom)
    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=5,
                                   min_samurai_gap=1, tracker=_FakeTracker(),
                                   fall_back_to_interpolation=False)
    assert out[1] is None


def test_returns_input_unchanged_when_there_is_nothing_to_bridge(tmp_path):
    resolved = [_det(0), _det(1), _det(2)]
    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=5,
                                   tracker=_FakeTracker())
    assert out == resolved


def test_missing_samurai_dependency_degrades_to_interpolation(monkeypatch, tmp_path):
    """The heavy dependency is optional; its absence must not break the pipeline."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("bed.possession.samurai_backend"):
            raise ImportError("sam2 not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    resolved = [_det(0, x=0.0), None, _det(2, x=100.0)]
    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=5)
    assert out[1] is not None  # interpolated rather than crashing


def test_short_gaps_are_interpolated_not_sent_to_samurai(monkeypatch, tmp_path):
    """SAMURAI does not measurably beat a straight line over a 1-2 frame gap, and
    costs ~0.8s of setup each. 61% of gaps in the training clips are a single frame,
    so routing those to interpolation removes most of the cost for no accuracy."""
    resolved = [_det(0, x=0.0), None, _det(2, x=100.0)]
    tracker = _FakeTracker({1: (999.0, 999.0, 1029.0, 1029.0)})
    monkeypatch.setattr("bed.tracking.samurai_bridge._track_gap", lambda *a, **k: tracker.boxes)

    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=25,
                                   min_samurai_gap=8, tracker=tracker)

    assert tracker.calls == 0                 # SAMURAI never invoked
    assert out[1] is not None
    assert 0.0 < out[1].x1 < 100.0            # interpolated, not the tracker's box


def test_long_gaps_still_go_to_samurai(monkeypatch, tmp_path):
    resolved = [_det(0, x=0.0)] + [None] * 10 + [_det(11, x=100.0)]
    boxes = {i: (500.0, 500.0, 530.0, 530.0) for i in range(1, 11)}
    calls = {"n": 0}

    def fake_track(*a, **k):
        calls["n"] += 1
        return boxes

    monkeypatch.setattr("bed.tracking.samurai_bridge._track_gap", fake_track)
    out = bridge_gaps_with_samurai(resolved, str(tmp_path / "v.mp4"), max_gap=25,
                                   min_samurai_gap=8, tracker=_FakeTracker())

    assert calls["n"] == 1                    # a 10-frame gap exceeds the threshold
    assert out[5].x1 == 500.0                 # filled by the tracker, not interpolated
