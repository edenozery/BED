import numpy as np
import pytest

from bed.common.detections import Detection
from bed.data_prep.hoop_features import (
    FEATURE_DIM,
    compute_hoop_centric_features,
    features_from_detections,
    load_feature_dataset,
    resample_features,
    save_feature_dataset,
)


def _ball(frame, x, y):
    return Detection(frame=frame, cls=0, x1=x - 2, y1=y - 2, x2=x + 2, y2=y + 2, conf=0.9)


def test_features_are_hoop_relative_and_normalized():
    positions = np.array([[100.0, 200.0]])
    feats = compute_hoop_centric_features(positions, hoop_center=(100.0, 100.0), width=1000, height=500)

    dx, dy, d, vx, vy = feats[0]
    assert dx == pytest.approx(0.0)          # same x as hoop
    assert dy == pytest.approx(0.2)          # (200-100)/500
    assert d == pytest.approx(0.2)
    assert (vx, vy) == (0.0, 0.0)            # first frame has no velocity


def test_velocity_is_finite_difference_of_position():
    positions = np.array([[0.0, 0.0], [100.0, 50.0], [200.0, 100.0]])
    feats = compute_hoop_centric_features(positions, hoop_center=(0.0, 0.0), width=100, height=100)

    assert feats[0, 3] == 0.0                 # no velocity on the first frame
    assert feats[1, 3] == pytest.approx(1.0)  # dx went 0 -> 1
    assert feats[2, 4] == pytest.approx(0.5)  # dy went 0.5 -> 1.0


def test_feature_dim_is_five():
    feats = compute_hoop_centric_features(np.zeros((3, 2)), (0.0, 0.0), 100, 100)
    assert feats.shape == (3, FEATURE_DIM)


def test_rejects_malformed_positions():
    with pytest.raises(ValueError):
        compute_hoop_centric_features(np.zeros(5), (0.0, 0.0), 100, 100)


def test_resample_pads_and_subsamples_to_exact_length():
    short = np.arange(6, dtype=np.float32).reshape(3, 2)
    assert resample_features(short, 7).shape == (7, 2)
    np.testing.assert_array_equal(resample_features(short, 7)[-1], short[-1])  # padded with last

    long = np.arange(40, dtype=np.float32).reshape(20, 2)
    out = resample_features(long, 5)
    assert out.shape == (5, 2)
    np.testing.assert_array_equal(out[0], long[0])
    np.testing.assert_array_equal(out[-1], long[-1])


def test_missing_ball_frames_are_carried_forward_not_zeroed():
    """Zero-filling gaps would fabricate huge fake velocities at every dropout,
    which is exactly the signal this model keys on."""
    hoop = Detection(frame=0, cls=1, x1=0, y1=0, x2=10, y2=10, conf=0.9)
    balls = [_ball(0, 100, 100), None, None, _ball(3, 100, 100)]

    feats = features_from_detections(balls, hoop, width=100, height=100, target_frames=4)

    assert feats.shape == (4, FEATURE_DIM)
    assert np.allclose(feats[:, 3], 0.0)  # position never actually moved -> no velocity
    assert np.allclose(feats[:, 4], 0.0)


def test_returns_none_without_a_hoop_or_ball():
    hoop = Detection(frame=0, cls=1, x1=0, y1=0, x2=10, y2=10, conf=0.9)
    assert features_from_detections([_ball(0, 1, 1)], None, 100, 100) is None
    assert features_from_detections([None, None], hoop, 100, 100) is None


def test_leading_gap_is_back_filled():
    hoop = Detection(frame=0, cls=1, x1=0, y1=0, x2=10, y2=10, conf=0.9)
    feats = features_from_detections([None, _ball(1, 50, 50)], hoop, 100, 100, target_frames=2)
    assert feats.shape == (2, FEATURE_DIM)
    assert np.isfinite(feats).all()


def test_dataset_round_trip(tmp_path):
    feats = [np.random.rand(10, FEATURE_DIM).astype(np.float32) for _ in range(3)]
    labels = [0, 1, 1]
    names = ["a_clip1", "b_clip1", "b_clip2"]

    path = tmp_path / "features.npz"
    save_feature_dataset(feats, labels, path, names)
    loaded_feats, loaded_labels, loaded_names = load_feature_dataset(path)

    assert loaded_feats.shape == (3, 10, FEATURE_DIM)
    np.testing.assert_array_equal(loaded_labels, labels)
    assert list(loaded_names) == names
