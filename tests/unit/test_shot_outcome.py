"""Unit tests for made/missed timing via the sliding-window rising edge.

Both behaviours pinned here were bugs found on real footage, not hypotheticals.
"""
from __future__ import annotations

import numpy as np
import pytest

from bed.shot_classification.outcome import (
    CONTAMINATION_MARGIN,
    NEUTRAL_PROB,
    changepoint,
)


def test_changepoint_finds_a_clean_step():
    values = np.array([0.1] * 10 + [0.9] * 10)
    index, gap = changepoint(values)
    assert index == 10
    assert gap == pytest.approx(0.8, abs=0.01)


def test_changepoint_finds_a_falling_step():
    """A miss makes the curve fall rather than rise; the detector must catch both."""
    values = np.array([0.35] * 8 + [0.1] * 12)
    index, _ = changepoint(values)
    assert index == 8


def test_changepoint_ignores_noise_after_the_transition():
    """The regression this replaced argmax(|diff|) for.

    On shot 1 of finals2025 the true step is at index 8, but a later noise wobble
    (0.41 -> 0.83) had a bigger single jump, so argmax(|diff|) reported index 19 and the
    resolution came out 1.3 s late.
    """
    values = np.array([0.30, 0.28, 0.27, 0.24, 0.15, 0.17, 0.21, 0.23,
                       0.58, 0.88, 0.82, 0.85, 0.60, 0.67, 0.86, 0.70,
                       0.62, 0.52, 0.41, 0.83, 0.52, 0.80])
    index, _ = changepoint(values)
    assert index == 8
    single_jump = int(np.argmax(np.abs(np.diff(values)))) + 1
    assert single_jump != index, "fixture must actually defeat the naive detector"


def test_changepoint_respects_the_minimum_flight_time():
    """A ball cannot reach the rim instantly, so an early step must not be selectable."""
    values = np.array([0.4, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    assert changepoint(values, first=1)[0] == 1
    assert changepoint(values, first=4)[0] >= 4


def test_contamination_is_upward_only():
    """A curve starting LOW is the normal 'no outcome yet' state.

    The first version flagged it as contaminated, which mis-flagged two shots whose
    timing was in fact accurate to 0.17 s. Only a HIGH start means the trailing window
    still covers a previous play's make.
    """
    low = np.array([0.07, 0.05, 0.04])
    high = np.array([0.78, 0.78, 0.91])
    assert not bool(low.mean() > NEUTRAL_PROB + CONTAMINATION_MARGIN)
    assert bool(high.mean() > NEUTRAL_PROB + CONTAMINATION_MARGIN)


def test_neutral_band_matches_the_measurement():
    """Both classes sit at ~0.35 while the outcome is outside the window (measured over
    120 held-out clips). The constant encodes that, so guard it against drift."""
    assert NEUTRAL_PROB == pytest.approx(0.35, abs=0.02)


def test_rim_track_from_sparse_interpolates_probed_frames():
    from bed.shot_classification.outcome import rim_track_from_sparse

    sparse = {f: (900.0, 200.0) for f in range(0, 300, 5)}
    track = rim_track_from_sparse(sparse, 300)
    assert track is not None
    assert track.centres.shape == (300, 2)
    x, y = track.at(137)            # a frame that was never probed
    assert x == pytest.approx(900.0, abs=3.0)
    assert y == pytest.approx(200.0, abs=3.0)


def test_rim_track_from_sparse_handles_no_detections():
    from bed.shot_classification.outcome import rim_track_from_sparse

    assert rim_track_from_sparse({}, 100) is None
