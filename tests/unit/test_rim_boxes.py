"""Unit tests for the robust rim track, on hand-built fixtures.

These pin the two failure modes measured on the real made/missed pool: the camera pans
(so a single held centre is wrong) and the basket detector intermittently jumps to the
other hoop (so a raw per-frame centre injects fake motion into the crop).
"""
from __future__ import annotations

import numpy as np
import pytest

from bed.data_prep.rim_boxes import RimTrack, rim_track_from_boxes


def boxes(centres, conf=0.8, half=18):
    """(N,5) [x1,y1,x2,y2,conf] from a list of (cx, cy) or None for a miss."""
    rows = []
    for c in centres:
        if c is None:
            rows.append([0, 0, 0, 0, 0.0])
        else:
            cx, cy = c
            rows.append([cx - half, cy - 8, cx + half, cy + 8, conf])
    return np.array(rows, dtype=float)


def test_static_camera_recovers_the_rim():
    track = rim_track_from_boxes(boxes([(900.0, 200.0)] * 200))
    assert track is not None
    x, y = track.at(100)
    assert x == pytest.approx(900.0, abs=2.0)
    assert y == pytest.approx(200.0, abs=2.0)
    assert track.outlier_fraction == 0.0
    assert track.detected_fraction == 1.0
    assert not track.unstable


def test_panning_camera_is_followed_not_averaged():
    """The whole reason for a per-frame track: a held centre is wrong at the extremes."""
    centres = [(400.0 + 3.0 * i, 200.0) for i in range(200)]  # pans 400 -> 997
    track = rim_track_from_boxes(boxes(centres))

    assert track.at(20)[0] < 550
    assert track.at(180)[0] > 850
    assert track.travel_px > 400

    held = float(np.median(track.centres[:, 0]))
    assert abs(track.at(180)[0] - held) > 200, "a single held centre would be far off here"


def test_hoop_switch_is_rejected_as_an_outlier():
    """The detector occasionally locks onto the opposite basket for a few frames."""
    centres = [(300.0, 200.0)] * 200
    for i in range(90, 100):
        centres[i] = (1100.0, 210.0)  # other hoop, 800 px away
    track = rim_track_from_boxes(boxes(centres))

    assert track.outlier_fraction > 0.0
    for frame in range(90, 100):
        assert track.at(frame)[0] == pytest.approx(300.0, abs=40.0), (
            "an 800 px jump must not reach the crop centre")


def test_missing_detections_are_interpolated():
    centres = [(500.0, 200.0)] * 100
    for i in range(40, 60):
        centres[i] = None
    track = rim_track_from_boxes(boxes(centres))
    assert track.detected_fraction == pytest.approx(0.8, abs=0.01)
    assert track.at(50)[0] == pytest.approx(500.0, abs=5.0)


def test_smoothing_removes_per_frame_jitter():
    rng = np.random.default_rng(0)
    noisy = [(600.0 + rng.normal(0, 12), 200.0 + rng.normal(0, 12)) for _ in range(300)]
    track = rim_track_from_boxes(boxes(noisy))
    step = np.abs(np.diff(track.centres[:, 0]))
    assert step.max() < 12.0, "smoothed centre should not jump frame to frame"


def test_too_few_detections_returns_none():
    assert rim_track_from_boxes(boxes([None] * 50)) is None
    assert rim_track_from_boxes(np.zeros((0, 5))) is None


def test_unstable_flag_fires_on_sparse_detection():
    centres = [None] * 100
    for i in range(0, 100, 4):  # only 25% detected
        centres[i] = (700.0, 200.0)
    track = rim_track_from_boxes(boxes(centres))
    assert track.detected_fraction == pytest.approx(0.25, abs=0.01)
    assert track.unstable


def test_at_clamps_out_of_range_frames():
    track = rim_track_from_boxes(boxes([(800.0, 200.0)] * 30))
    assert track.at(-5) == track.at(0)
    assert track.at(9999) == track.at(29)


def test_rim_track_is_one_entry_per_source_frame():
    track = rim_track_from_boxes(boxes([(800.0, 200.0)] * 137))
    assert isinstance(track, RimTrack)
    assert track.centres.shape == (137, 2)
