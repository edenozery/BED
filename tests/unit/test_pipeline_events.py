"""Unit tests for the event pipeline's pure logic: cache keys, runs, and placement.

These cover the parts that decide *which frame* a shot is reported at, on synthetic
curves -- no models, no video. The end-to-end behaviour is verified separately by running
`bed analyze` on real footage and checking it reproduces the numbers in CLAUDE.md.
"""
import numpy as np
import pytest

from bed.pipeline.events import (DEFAULT_MIN_CONSECUTIVE, DEFAULT_PLACEMENT, PLACEMENTS,
                                 Release, place_in_run, releases_from_curve, runs_above)
from bed.pipeline.stages import cache_key, plan_chunks


def test_cache_key_matches_the_legacy_script_convention():
    """The scripts built caches as `<stem>_<start>-<end>_c<conf>`. Keeping the format
    means existing caches are reused rather than silently recomputed (ball detection over
    2000 frames is minutes)."""
    from pathlib import Path

    assert cache_key(Path("videos/finals2025.mp4"), 0, 2013, 0.1) == "finals2025_0-2013_c0.1"


def test_runs_require_strictly_consecutive_windows():
    """Bridging sub-threshold dips chained isolated spikes into apparently-sustained runs
    and was the source of every false positive on real footage."""
    probs = [0.9, 0.9, 0.1, 0.9, 0.9]          # two spikes, not one run
    assert runs_above(probs, 0.5, min_consecutive=4) == []
    assert runs_above(probs, 0.5, min_consecutive=2) == [(0, 1), (3, 4)]


def test_runs_shorter_than_the_minimum_are_dropped():
    probs = [0.1] + [0.9] * 3 + [0.1] + [0.9] * 6
    assert runs_above(probs, 0.5, min_consecutive=5) == [(5, 10)]


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_every_placement_lands_within_the_run_plus_its_offset(placement):
    centres = list(range(100, 200, 5))
    probs = [0.6, 0.7, 0.9, 0.95, 0.9] + [0.8] * 15
    half = 22
    frame = place_in_run(centres, probs, 0, len(probs) - 1, placement, 0.5, half)
    assert centres[0] <= frame <= centres[-1] + half


def test_unknown_placement_is_rejected_rather_than_silently_defaulting():
    with pytest.raises(ValueError, match="Unknown placement"):
        place_in_run([0, 1, 2], [0.9, 0.9, 0.9], 0, 2, "argmax", 0.5, 10)


def test_middle_depends_on_both_run_ends_and_halfmax_does_not():
    """This is exactly why halfmax scores better on the hand labels, and it is not
    hypothetical: two files holding identical footage produced runs of different length
    (a marginal window at one end flipping), which moved `middle` and would not have
    moved `halfmax`."""
    centres = list(range(0, 100, 5))
    probs = [0.9] * 20
    short = place_in_run(centres, probs, 0, 9, "middle", 0.5, 10)
    long = place_in_run(centres, probs, 0, 15, "middle", 0.5, 10)
    assert short != long, "middle should move when the run's far end moves"

    short_hm = place_in_run(centres, probs, 0, 9, "halfmax", 0.5, 10)
    long_hm = place_in_run(centres, probs, 0, 15, "halfmax", 0.5, 10)
    assert short_hm == long_hm, "halfmax reads only the rising side"


def test_the_half_window_offset_is_applied_to_rising_side_estimators_only():
    """The model responds once its window END reaches the release, so the rise precedes
    the event by half a window. Estimators anchored to the run's centre must NOT add it,
    because the two ends' offsets already cancel."""
    centres = list(range(0, 100, 5))
    probs = [0.9] * 20
    assert (place_in_run(centres, probs, 0, 19, "edge", 0.5, 22)
            - place_in_run(centres, probs, 0, 19, "start", 0.5, 22)) == 22
    assert place_in_run(centres, probs, 0, 19, "middle", 0.5, 22) in centres


def test_overlapping_releases_are_deduplicated_keeping_the_stronger():
    """Two runs within the separation window are the same shot seen twice."""
    plan = [(f, 0) for f in range(0, 400, 4)]
    probs = np.zeros(len(plan))
    probs[10:20] = 0.7        # weaker
    probs[22:32] = 0.95       # stronger, ~48 frames later
    releases = releases_from_curve(plan, probs, half=10, fps=30.0, threshold=0.5,
                                   min_consecutive=5, placement="middle",
                                   min_separation_sec=4.0)
    assert len(releases) == 1
    assert releases[0].probability == pytest.approx(0.95)


def test_distinct_shots_survive_deduplication():
    plan = [(f, 0) for f in range(0, 1200, 4)]
    probs = np.zeros(len(plan))
    probs[10:20] = 0.9
    probs[200:210] = 0.9      # ~760 frames later, unambiguously separate
    releases = releases_from_curve(plan, probs, half=10, fps=30.0, threshold=0.5,
                                   min_consecutive=5, placement="middle",
                                   min_separation_sec=2.0)
    assert len(releases) == 2


def test_windows_are_grouped_by_segment_so_runs_never_span_a_scene_cut():
    """A run must not form across a cut: the two sides are unrelated scenes, and the
    model's output on a straddling window is meaningless rather than merely noisy."""
    # same frame positions, but split across two segments
    plan = [(f, 0) for f in range(0, 40, 4)] + [(f, 40) for f in range(40, 80, 4)]
    probs = np.full(len(plan), 0.9)
    releases = releases_from_curve(plan, probs, half=10, fps=30.0, threshold=0.5,
                                   min_consecutive=5, placement="middle",
                                   min_separation_sec=0.1)
    assert len(releases) == 2, "each segment should yield its own run"
    assert {r.run[0] for r in releases} == {0, 40}


def test_shipped_defaults_are_the_documented_ones():
    assert DEFAULT_PLACEMENT == "middle"
    assert DEFAULT_MIN_CONSECUTIVE == 5


def test_short_range_needs_no_chunking():
    assert plan_chunks(0, 900, 2500, 240) == [(0, 900, 0, 900)]


def test_chunk_cores_tile_the_range_exactly_once():
    """Every frame must be owned by exactly one chunk: a gap loses shots, an overlap
    reports them twice. Checked on a real full-game length."""
    chunks = plan_chunks(0, 16685, 2500, 240)
    cores = [(core_start, core_end) for _ls, _le, core_start, core_end in chunks]
    assert cores[0][0] == 0 and cores[-1][1] == 16685
    for (_a, end), (start, _b) in zip(cores, cores[1:]):
        assert end == start, "chunk cores must be contiguous with no gap or overlap"


def test_chunks_load_context_around_their_core():
    """A chunk must see `overlap` frames beyond its core on each side, so an event at the
    boundary is analyzed with the same information it would have mid-chunk. The binding
    constraint is the made/missed window, which starts 5.2 s before the release."""
    overlap = 240
    for load_start, load_end, core_start, core_end in plan_chunks(0, 16685, 2500, overlap):
        if core_start > 0:
            assert core_start - load_start >= overlap
        if core_end < 16685:
            assert load_end - core_end >= overlap


def test_chunk_too_small_for_its_overlap_is_rejected():
    with pytest.raises(ValueError, match="too small for overlap"):
        plan_chunks(0, 10000, 400, 240)


def test_release_serialises_with_stable_rounding():
    release = Release(frame=100, time=3.3333333, probability=0.8888888,
                      run=[90, 110], run_length=7, placement="middle")
    payload = release.to_dict()
    assert payload["time"] == 3.333
    assert payload["probability"] == 0.8889
