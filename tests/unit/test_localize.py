"""Unit tests for release-frame localisation, on hand-built fixtures.

The point of these is the property that motivates the module: a window classifier's
response to a single shot is a *plateau* as wide as the window, so its argmax is not
the release. These assert that the kinematic stage recovers the release anyway.
"""
from __future__ import annotations

import numpy as np
import pytest

from bed.common.detections import Detection
from bed.possession.spans import PossessionSpan
from bed.shot_classification.base import ShotResult
from bed.shot_classification.localize import (
    backtrack_release,
    ball_vertical_series,
    find_ascent_onsets,
    locate_shots,
    probability_curve,
    suppress_close_events,
)

FPS = 30.0
HEIGHT = 1080


def ball_at(frame: int, cx: float, cy: float) -> Detection:
    return Detection(frame=frame, cls=0, x1=cx - 15, y1=cy - 15, x2=cx + 15, y2=cy + 15, conf=0.9)


def track_with_shot(num_frames: int, release: int, dwell_y: float = 700.0) -> list:
    """Ball sits still at `dwell_y`, then rises steeply from `release`."""
    track = []
    for i in range(num_frames):
        cy = dwell_y if i < release else dwell_y - 12.0 * (i - release)
        track.append(ball_at(i, 640.0, max(cy, 100.0)))
    return track


def plateau_windows(num_frames: int, release: int, window: int = 150, stride: int = 3) -> list:
    """The response an honest 5s-window classifier gives one shot: high for every
    window containing the release, low elsewhere."""
    out = []
    for start in range(0, num_frames - window + 1, stride):
        end = start + window - 1
        prob = 0.95 if start <= release <= end else 0.05
        out.append(ShotResult(start_frame=start, end_frame=end, start_time=start / FPS,
                              end_time=end / FPS, shot_prob=prob, is_shot=prob >= 0.5))
    return out


def test_probability_curve_interpolates_to_window_centres():
    windows = [
        ShotResult(0, 99, 0.0, 3.3, 0.2, False),
        ShotResult(100, 199, 3.3, 6.6, 0.8, True),
    ]
    curve = probability_curve(windows, 200)
    assert curve.shape == (200,)
    # centres are frames 49.5 and 149.5; values pinned there, monotone between
    assert curve[49] == pytest.approx(0.2, abs=0.02)
    assert curve[150] == pytest.approx(0.8, abs=0.02)
    assert np.all(np.diff(curve[49:150]) >= -1e-9)
    # outside the centres the curve holds the nearest value rather than extrapolating
    assert curve[0] == pytest.approx(0.2, abs=0.02)
    assert curve[-1] == pytest.approx(0.8, abs=0.02)


def test_probability_curve_handles_no_windows():
    assert np.array_equal(probability_curve([], 10), np.zeros(10))


def test_find_ascent_onsets_flags_the_launch():
    onsets = find_ascent_onsets(track_with_shot(200, release=80), FPS, HEIGHT)
    assert onsets, "a 12 px/frame climb must register as an ascent"
    assert min(abs(o - 80) for o in onsets) <= 5


def test_find_ascent_onsets_ignores_a_stationary_ball():
    still = [ball_at(i, 640.0, 700.0) for i in range(200)]
    assert find_ascent_onsets(still, FPS, HEIGHT) == []


def test_find_ascent_onsets_ignores_a_falling_ball():
    falling = [ball_at(i, 640.0, 200.0 + 10.0 * i) for i in range(100)]
    assert find_ascent_onsets(falling, FPS, HEIGHT) == []


def test_find_ascent_onsets_requires_a_sustained_rise():
    """A one-frame blip -- a detector jitter -- is not a launch."""
    jittery = [ball_at(i, 640.0, 700.0 - (40.0 if i == 50 else 0.0)) for i in range(120)]
    assert find_ascent_onsets(jittery, FPS, HEIGHT, min_ascent_frames=4) == []


def test_find_ascent_onsets_tolerates_gaps_in_the_track():
    track = track_with_shot(200, release=80)
    for i in range(40, 46):
        track[i] = None
    onsets = find_ascent_onsets(track, FPS, HEIGHT)
    assert onsets and min(abs(o - 80) for o in onsets) <= 5


def test_locate_shots_beats_the_plateau_argmax():
    """The regression this module exists to prevent.

    The classifier plateau is ~150 frames wide, so peak-picking it can be seconds off.
    Using the ball track must land within a few frames of the true release.
    """
    release = 300
    track = track_with_shot(600, release=release)
    windows = plateau_windows(600, release=release)

    events = locate_shots(windows, track, fps=FPS, frame_height=HEIGHT)
    assert len(events) == 1
    assert events[0].evidence == "ascent"
    assert abs(events[0].release_frame - release) <= 5

    # the plateau's own argmax is far worse -- this is the baseline being improved on
    curve = probability_curve(windows, 600)
    assert abs(int(np.argmax(curve)) - release) > 30


def test_locate_shots_upgrades_evidence_when_possession_ends_there():
    release = 300
    events = locate_shots(
        plateau_windows(600, release=release),
        track_with_shot(600, release=release),
        fps=FPS, frame_height=HEIGHT,
        possession_spans=[PossessionSpan(start_frame=200, end_frame=release, bbox=(0, 0, 10, 10))],
    )
    assert len(events) == 1
    assert events[0].evidence == "possession_end+ascent"
    assert events[0].possessor_bbox == (0, 0, 10, 10)


def test_locate_shots_falls_back_to_peak_when_the_ball_never_launches():
    still = [ball_at(i, 640.0, 700.0) for i in range(600)]
    events = locate_shots(plateau_windows(600, release=300), still, fps=FPS, frame_height=HEIGHT)
    assert len(events) == 1
    assert events[0].evidence == "peak_only"


def test_locate_shots_returns_nothing_when_the_gate_never_fires():
    quiet = [ShotResult(s, s + 149, s / FPS, (s + 150) / FPS, 0.05, False) for s in range(0, 450, 3)]
    assert locate_shots(quiet, track_with_shot(600, 300), fps=FPS, frame_height=HEIGHT) == []


def test_locate_shots_separates_two_distinct_shots():
    track = [ball_at(i, 640.0, 700.0) for i in range(900)]
    for release in (200, 600):
        for i in range(release, min(release + 40, 900)):
            track[i] = ball_at(i, 640.0, max(700.0 - 12.0 * (i - release), 100.0))

    windows = []
    for start in range(0, 750, 3):
        end = start + 149
        prob = 0.95 if any(start <= r <= end for r in (200, 600)) else 0.05
        windows.append(ShotResult(start, end, start / FPS, (end + 1) / FPS, prob, prob >= 0.5))

    events = locate_shots(windows, track, fps=FPS, frame_height=HEIGHT)
    assert len(events) == 2
    assert abs(events[0].release_frame - 200) <= 6
    assert abs(events[1].release_frame - 600) <= 6


def test_dribbling_is_not_a_launch():
    """Every dribble bounce is a rising run. Measured on real footage an unfiltered
    rule fires ~59 times a minute; duration and total rise are what reject the mode."""
    track = []
    for i in range(300):
        phase = i % 20                      # ~1.5 bounces/sec
        cy = 700.0 - 60.0 * np.sin(np.pi * phase / 20.0)   # 60 px of travel
        track.append(ball_at(i, 640.0, cy))
    assert find_ascent_onsets(track, FPS, HEIGHT) == []


def test_a_real_launch_still_survives_the_dribble_filter():
    onsets = find_ascent_onsets(track_with_shot(300, release=100), FPS, HEIGHT)
    assert onsets and min(abs(o - 100) for o in onsets) <= 5


def test_scene_cut_does_not_fabricate_a_launch():
    """A camera change moves the ball hundreds of pixels in one frame.

    Confirmed on finals2025.mp4: a player dribbling up court produced a 468 px
    "ascent" that was entirely the cut at frame 803.
    """
    track = []
    for i in range(200):
        # before the cut the ball is low and flat (being dribbled); after it, a
        # different camera shows it already high and climbing
        cy = 900.0 if i < 100 else 500.0 - 8.0 * (i - 100)
        track.append(ball_at(i, 640.0, max(cy, 60.0)))

    naive = find_ascent_onsets(track, FPS, HEIGHT)
    guarded = find_ascent_onsets(track, FPS, HEIGHT, scene_cuts=[100])

    # the cut splices the flat pre-cut stretch onto the post-cut climb, so the naive
    # rule reports a launch that began while the player was still dribbling
    assert any(o < 100 for o in naive), "fixture must trip the naive rule"
    assert all(o >= 100 for o in guarded)


def test_scene_cuts_do_not_hide_a_genuine_launch_elsewhere():
    track = track_with_shot(400, release=200)
    onsets = find_ascent_onsets(track, FPS, HEIGHT, scene_cuts=[50, 350])
    assert onsets and min(abs(o - 200) for o in onsets) <= 5


def test_saturated_gate_still_separates_shots():
    """The failure mode on real continuous footage.

    The classifier fires on ~93% of windows of a full game, so the whole clip is one
    positive region. Keying events off regions would report a single shot; keying them
    off ball launches recovers all three.
    """
    releases = (150, 450, 750)
    track = [ball_at(i, 640.0, 700.0) for i in range(1000)]
    for release in releases:
        for i in range(release, release + 40):
            track[i] = ball_at(i, 640.0, max(700.0 - 12.0 * (i - release), 100.0))

    saturated = [ShotResult(s, s + 149, s / FPS, (s + 150) / FPS, 0.98, True)
                 for s in range(0, 850, 3)]

    curve = probability_curve(saturated, 1000)
    assert (curve >= 0.5).mean() == 1.0, "fixture must represent a fully saturated gate"

    events = locate_shots(saturated, track, fps=FPS, frame_height=HEIGHT)
    assert len(events) == 3
    for event, release in zip(events, releases):
        assert abs(event.release_frame - release) <= 6


def test_nms_prefers_possession_corroborated_evidence_over_confidence():
    """Once the gate saturates every candidate has the same probability, so evidence
    quality has to break the tie -- not the arbitrary ordering confidence would give."""
    from bed.shot_classification.localize import ShotEvent

    weak = ShotEvent(100, 100 / FPS, 0.99, "ascent", 0, 200)
    strong = ShotEvent(108, 108 / FPS, 0.98, "possession_end+ascent", 0, 200)

    kept = suppress_close_events([weak, strong], min_separation_frames=45)
    assert [e.evidence for e in kept] == ["possession_end+ascent"]


def drive_then_shoot(num_frames=400, drive_start=100, release=250, arrival=290, rim_y=300.0):
    """A drive to the basket: dribble bounces, then the actual shot.

    Both the dribbling and the shot make the ball rise, which is exactly the case that
    defeats "first ascent in the window" localisation.
    """
    track = []
    for i in range(num_frames):
        if i < drive_start:
            cy = 800.0
        elif i < release:
            cy = 800.0 - 40.0 * abs(np.sin(np.pi * (i - drive_start) / 25.0))  # dribbling
        elif i <= arrival:
            # released at 760, apex ~227 well above the rim, arriving exactly at rim_y
            t = (i - release) / max(arrival - release, 1)
            cy = 760.0 - 1460.0 * t + 1000.0 * t * t
        else:
            cy = rim_y + 8.0 * (i - arrival)
        track.append(ball_at(i, 1000.0, cy))
    return track


def test_rim_backtracking_finds_the_shot_not_the_drive():
    """The regression that motivated rim-first localisation.

    Scanning forward for the first qualifying ascent picks the drive; on real footage
    that was ~2 s early. Backtracking from the rim arrival must find the real release.
    """
    release, arrival = 250, 290
    track = drive_then_shoot(release=release, arrival=arrival)
    rim = {f: (1000.0, 300.0) for f in range(0, 400, 5)}

    windows = [ShotResult(s, s + 149, s / FPS, (s + 150) / FPS, 0.9, True) for s in range(0, 250, 3)]
    events = locate_shots(windows, track, fps=FPS, frame_height=HEIGHT, rim_positions=rim)

    assert len(events) == 1
    assert abs(events[0].release_frame - release) <= 10, (
        f"got {events[0].release_frame}, expected ~{release}")
    # and specifically NOT the drive, which is what the forward scan would return
    assert events[0].release_frame > 200


def test_rim_gate_rejects_a_ball_that_never_reaches_the_hoop():
    track = track_with_shot(400, release=100)          # rises, but nowhere near the rim
    rim = {f: (100.0, 300.0) for f in range(0, 400, 5)}  # hoop far to the left
    windows = [ShotResult(s, s + 149, s / FPS, (s + 150) / FPS, 0.9, True) for s in range(0, 250, 3)]

    assert locate_shots(windows, track, fps=FPS, frame_height=HEIGHT, rim_positions=rim) == []


def test_backtrack_release_stops_at_the_segment_start():
    """A shot released before a camera cut cannot be timed; it must not walk back past it."""
    track = drive_then_shoot(release=250, arrival=290)
    cy, _ = ball_vertical_series(track)
    assert backtrack_release(cy, 290, FPS, segment_start=270) == 270


def test_suppress_close_events_keeps_the_confident_one():
    from bed.shot_classification.localize import ShotEvent

    a = ShotEvent(100, 100 / FPS, 0.6, "ascent", 0, 200)
    b = ShotEvent(110, 110 / FPS, 0.9, "ascent", 0, 200)
    far = ShotEvent(400, 400 / FPS, 0.7, "ascent", 300, 500)

    kept = suppress_close_events([a, b, far], min_separation_frames=45)
    assert [e.release_frame for e in kept] == [110, 400]
