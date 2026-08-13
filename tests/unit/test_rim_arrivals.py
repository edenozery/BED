"""Unit tests for rim-arrival extraction on synthetic made/missed trajectories.

The aligned crop variant is only as good as these frames, and `localize.py`'s thresholds
were tuned by eye on one broadcast video, so the contract worth pinning is: the arrival
lands on the rim-plane crossing, and when it cannot be found the `source` tag says so
rather than the guess passing as an alignment.
"""
from __future__ import annotations

import numpy as np
import pytest

from bed.common.detections import Detection
from bed.data_prep.rim_arrivals import TRACK_STRIDE, arrival_for_clip
from bed.data_prep.rim_boxes import RimTrack

RIM_X, RIM_Y = 900.0, 200.0


def rim_track(num_source_frames: int, unstable: bool = False) -> RimTrack:
    centres = np.tile(np.array([RIM_X, RIM_Y]), (num_source_frames, 1))
    return RimTrack(centres=centres, outlier_fraction=0.5 if unstable else 0.0,
                    detected_fraction=1.0, travel_px=5.0)


def write_track(tmp_path, detections):
    from bed.common.detections import write_jsonl

    path = tmp_path / "clip.jsonl"
    write_jsonl(detections, path)
    return path


def ball(frame: int, cx: float, cy: float) -> Detection:
    return Detection(frame=frame, cls=0, x1=cx - 10, y1=cy - 10, x2=cx + 10, y2=cy + 10, conf=0.85)


def shot_track(num_track_frames: int, arrival_track_frame: int):
    """Ball arcs up and descends into the rim at `arrival_track_frame`."""
    out = []
    for i in range(num_track_frames):
        t = (i - arrival_track_frame) / 20.0
        cy = RIM_Y + 700.0 * t * t          # minimum (at the rim) exactly at arrival
        cx = RIM_X - 260.0 * t
        out.append(ball(i, cx, min(cy, 1400.0)))
    return out


def test_arrival_lands_on_the_rim_crossing(tmp_path):
    arrival_track = 60
    path = write_track(tmp_path, shot_track(120, arrival_track))

    result = arrival_for_clip("1_cropped", "shot_made", path, rim_track(240))

    assert result.source == "rim_arrival"
    # reported in SOURCE frames, so it must be ~2x the track index
    assert result.arrival_frame == pytest.approx(arrival_track * TRACK_STRIDE, abs=2 * TRACK_STRIDE)
    assert result.rim_distance < 30.0
    assert result.ball_coverage == 1.0


def test_source_frames_not_track_frames(tmp_path):
    """A stride bug here would silently misalign every aligned clip by 2x."""
    path = write_track(tmp_path, shot_track(120, 30))
    result = arrival_for_clip("1_cropped", "shot_made", path, rim_track(240))
    assert result.arrival_frame > 40, "looks like a track index leaked through unscaled"


def test_ball_that_never_reaches_the_rim_falls_back(tmp_path):
    far = [ball(i, 200.0, 600.0) for i in range(100)]     # nowhere near the hoop
    result = arrival_for_clip("2_cropped", "shot_missed", write_track(tmp_path, far), rim_track(200))

    assert result.source == "min_distance"
    assert result.rim_distance > 150.0


def test_no_ball_track_is_flagged_not_guessed_silently(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    result = arrival_for_clip("3_cropped", "shot_made", path, rim_track(200))

    assert result.source == "clip_centre"
    assert result.ball_coverage == 0.0


def test_missing_track_file_does_not_raise(tmp_path):
    result = arrival_for_clip("4_cropped", "shot_made", tmp_path / "nope.jsonl", rim_track(200))
    assert result.source == "clip_centre"


def test_rim_instability_is_propagated(tmp_path):
    path = write_track(tmp_path, shot_track(120, 60))
    result = arrival_for_clip("5_cropped", "shot_made", path, rim_track(240, unstable=True))
    assert result.rim_unstable is True


def test_sparse_ball_track_reports_coverage(tmp_path):
    sparse = [d for d in shot_track(120, 60) if d.frame % 3 == 0]
    result = arrival_for_clip("6_cropped", "shot_made", write_track(tmp_path, sparse), rim_track(240))
    assert result.ball_coverage == pytest.approx(1 / 3, abs=0.05)


def test_summarize_reports_confident_fraction():
    from bed.data_prep.rim_arrivals import summarize

    rows = {
        "a": {"source": "rim_arrival", "rim_unstable": False, "ball_coverage": 0.9},
        "b": {"source": "rim_arrival", "rim_unstable": False, "ball_coverage": 0.8},
        "c": {"source": "min_distance", "rim_unstable": True, "ball_coverage": 0.4},
    }
    text = summarize(rows)
    assert "3 clips" in text
    assert "66.7%" in text  # confident alignment


def test_frame_range_windows_around_the_arrival():
    from bed.data_prep.rim_clips import _frame_range

    # 60 fps, +/-0.5 s => 30 frames either side
    assert _frame_range(150, 300, 60.0, 0.5) == (120, 181)
    # clamped at the clip edges
    assert _frame_range(5, 300, 60.0, 0.5) == (0, 36)
    assert _frame_range(295, 300, 60.0, 0.5) == (265, 300)
    # no window => whole clip
    assert _frame_range(150, 300, 60.0, None) == (0, 300)
    # no arrival => whole clip
    assert _frame_range(None, 300, 60.0, 0.5) == (0, 300)
