import numpy as np
import pytest

from bed.common.detections import Detection
from bed.tracking.factory import select_strategy


def _linear_trajectory_with_gaps(missing_frames=(5, 6), n=10, with_embeddings=False):
    rng = np.random.default_rng(0)
    base_emb = rng.normal(size=8).astype("float32") if with_embeddings else None
    detections_by_frame = []
    for i in range(n):
        frame_dets = []
        if i not in missing_frames:
            x, y = 100 + i * 5, 100 + i * 3
            emb = (base_emb + rng.normal(scale=0.01, size=8)).tolist() if with_embeddings else None
            frame_dets.append(Detection(frame=i, cls=0, x1=x, y1=y, x2=x + 10, y2=y + 10, conf=0.8, embedding=emb))
        detections_by_frame.append(frame_dets)
    return detections_by_frame


@pytest.mark.parametrize("strategy_name", ["bytetrack", "offline_dp", "windowed_dp"])
def test_strategy_returns_one_result_per_frame(strategy_name):
    kwargs = {"sim_min": 0.0} if strategy_name == "windowed_dp" else {}
    detections_by_frame = _linear_trajectory_with_gaps(with_embeddings=(strategy_name == "windowed_dp"))
    tracker = select_strategy(strategy_name, **kwargs)
    result = tracker.track(detections_by_frame)
    assert len(result) == len(detections_by_frame)
    assert all(r is None or isinstance(r, Detection) for r in result)


def test_bytetrack_falls_back_to_highest_confidence_without_history():
    detections_by_frame = [
        [
            Detection(frame=0, cls=0, x1=0, y1=0, x2=10, y2=10, conf=0.3),
            Detection(frame=0, cls=0, x1=50, y1=50, x2=60, y2=60, conf=0.9),
        ]
    ]
    tracker = select_strategy("bytetrack")
    result = tracker.track(detections_by_frame)
    assert result[0].conf == 0.9


def test_bytetrack_prefers_spatially_consistent_detection_over_time():
    prior = Detection(frame=0, cls=0, x1=100, y1=100, x2=110, y2=110, conf=0.9)
    next_frame_candidates = [
        Detection(frame=1, cls=0, x1=500, y1=500, x2=510, y2=510, conf=0.95),  # far, higher conf
        Detection(frame=1, cls=0, x1=105, y1=105, x2=115, y2=115, conf=0.5),  # near, lower conf
    ]
    tracker = select_strategy("bytetrack", max_distance=50)
    result = tracker.track([[prior], next_frame_candidates])
    assert result[-1].conf == 0.5  # the spatially-consistent one, not the higher-confidence outlier


def test_windowed_dp_rejects_spatial_outlier_and_interpolates_gap():
    detections_by_frame = _linear_trajectory_with_gaps(missing_frames=(5,), n=10, with_embeddings=True)
    # inject a far-away, dissimilar false positive at frame 7
    rng = np.random.default_rng(1)
    detections_by_frame[7].append(
        Detection(frame=7, cls=0, x1=900, y1=900, x2=910, y2=910, conf=0.99, embedding=rng.normal(size=8).tolist())
    )

    tracker = select_strategy("windowed_dp", gap_max=8, gap_fill_max=4, sim_min=0.9, v_max=20)
    boxes, statuses, stats = tracker.track_with_stats(detections_by_frame)

    assert statuses[5] == "interpolated"
    assert boxes[5] is not None
    # the false positive must not be the chosen detection for frame 7
    assert boxes[7].x1 < 900
    assert stats["removed"] >= 1


def test_offline_dp_handles_empty_input():
    tracker = select_strategy("offline_dp")
    assert tracker.track([]) == []


def test_offline_dp_segments_split_at_cuts():
    # this is the mechanism behind "resets tracking at scene cuts": a declared cut
    # frame is excluded from both neighboring segments (treated as an unreliable
    # transition frame, matching the cut-zone blanking philosophy of the original
    # batch_smoothing_filter.py) and the video is optimized as independent segments.
    tracker = select_strategy("offline_dp")
    assert tracker._segments((0, 10), {5}) == [(0, 4), (6, 10)]
    assert tracker._segments((0, 10), set()) == [(0, 10)]
    assert tracker._segments((0, 10), {3, 7}) == [(0, 2), (4, 6), (8, 10)]


def test_offline_dp_follows_a_moving_ball_rather_than_declaring_it_absent():
    """Regression: transition cost used raw squared pixels, so at 1080p a normal
    ~20px/frame ball motion cost ~8x more than declaring "no ball". The DP returned
    "no ball" for 29 of 30 frames on real footage (0.033 accuracy against
    hand-labeled ground truth). Cost is now normalized by max_dist.
    """
    from bed.common.detections import Detection
    from bed.tracking.offline_dp_strategy import OfflineDPTracker

    # a ball moving 20px/frame -- entirely ordinary motion at 1080p
    frames = [[Detection(frame=i, cls=0, x1=100 + 20 * i, y1=500, x2=120 + 20 * i, y2=520, conf=0.85)]
              for i in range(20)]

    resolved = OfflineDPTracker().track(frames)
    assert sum(1 for d in resolved if d is not None) == 20


def test_offline_dp_motion_cost_is_resolution_independent():
    """A jump of max_dist should cost lambda_dist whatever the pixel scale, so the
    defaults don't silently break on a different resolution."""
    from bed.common.detections import Detection
    from bed.tracking.offline_dp_strategy import OfflineDPTracker

    def cost(dist, max_dist):
        t = OfflineDPTracker(lambda_dist=1.0, max_dist=max_dist)
        a = Detection(frame=0, cls=0, x1=0, y1=0, x2=10, y2=10, conf=0.9)
        b = Detection(frame=1, cls=0, x1=dist, y1=0, x2=dist + 10, y2=10, conf=0.9)
        return t._transition_cost(a, b)

    assert cost(150, 150) == pytest.approx(1.0)
    assert cost(300, 300) == pytest.approx(1.0)   # same relative jump, same cost
    assert cost(75, 150) == pytest.approx(0.25)   # half the reach -> quarter the cost
