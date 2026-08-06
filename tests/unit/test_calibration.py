import numpy as np
import pytest

from bed.calibration.court import (
    COURT_LENGTH_CM,
    COURT_WIDTH_CM,
    GRID_COLS,
    GRID_ROWS,
    NUM_GRID_POINTS,
    NUM_HEATMAP_CHANNELS,
    NUM_KEYPOINTS,
    court_keypoints_2d,
    court_keypoints_3d,
    is_planar_keypoint,
)
from bed.calibration.homography import Homography, fit_homography


# ---- court model -----------------------------------------------------------


def test_keypoint_counts_match_the_networks_output_channels():
    assert NUM_GRID_POINTS == GRID_ROWS * GRID_COLS == 91
    assert NUM_KEYPOINTS == 93  # grid + 2 baskets
    assert NUM_HEATMAP_CHANNELS == 94  # + background
    assert court_keypoints_3d().shape == (NUM_KEYPOINTS, 3)


def test_grid_points_lie_on_the_court_plane_and_baskets_do_not():
    points = court_keypoints_3d()
    assert np.all(points[:NUM_GRID_POINTS, 2] == 0.0)
    assert np.all(points[NUM_GRID_POINTS:, 2] != 0.0)  # baskets are above the floor


def test_planar_keypoints_exclude_the_baskets():
    """Including a basket centre in a planar homography fit would bias it -- they
    sit 305cm above the court plane."""
    assert is_planar_keypoint(0)
    assert is_planar_keypoint(NUM_GRID_POINTS - 1)
    assert not is_planar_keypoint(NUM_GRID_POINTS)      # first basket
    assert not is_planar_keypoint(NUM_KEYPOINTS - 1)    # second basket
    assert court_keypoints_2d().shape == (NUM_GRID_POINTS, 2)


def test_grid_spans_the_court_length():
    grid = court_keypoints_2d()
    assert grid[:, 0].min() == pytest.approx(0.0)
    assert grid[:, 0].max() == pytest.approx(COURT_LENGTH_CM)


def test_row_spacing_grows_with_distance():
    """The perspective-aware part of KaliCalib: rows further from the camera are
    spaced further apart in world units so they stay separable in the image."""
    grid = court_keypoints_2d()
    row_y = [grid[r * GRID_COLS][1] for r in range(GRID_ROWS)]
    gaps = [row_y[i] - row_y[i + 1] for i in range(GRID_ROWS - 1)]
    assert all(b > a for a, b in zip(gaps, gaps[1:])), f"expected growing gaps, got {gaps}"
    assert gaps[0] == pytest.approx(175.0)


def test_first_row_is_the_far_sideline():
    assert court_keypoints_2d()[0][1] == pytest.approx(COURT_WIDTH_CM)


# ---- homography ------------------------------------------------------------


def _synthetic_keypoints(matrix, indices=range(20)):
    """Project real court points through a known matrix to make exact detections."""
    court = court_keypoints_2d()
    out = {}
    for i in indices:
        p = np.append(court[i], 1.0) @ matrix.T
        out[int(i)] = (p[0] / p[2], p[1] / p[2])
    return out


def test_recovers_a_known_homography():
    truth = np.array([[0.5, 0.05, 100.0], [0.02, 0.4, 50.0], [1e-5, 2e-5, 1.0]])
    result = fit_homography(_synthetic_keypoints(truth))

    assert result is not None
    assert result.reprojection_error_px < 1e-3
    assert result.num_inliers == result.num_points_used  # noise-free -> all inliers

    court = court_keypoints_2d()[:5]
    expected = np.array([(p := np.append(c, 1.0) @ truth.T)[:2] / p[2] for c in court])
    # sub-millipixel: RANSAC's refinement leaves ~1e-5px of float noise
    np.testing.assert_allclose(result.court_to_image(court), expected, atol=1e-3)


def test_returns_none_with_too_few_points():
    assert fit_homography({0: (1.0, 2.0), 1: (3.0, 4.0)}) is None
    assert fit_homography({}) is None


def test_basket_keypoints_are_ignored_when_fitting():
    truth = np.array([[0.5, 0.05, 100.0], [0.02, 0.4, 50.0], [1e-5, 2e-5, 1.0]])
    keypoints = _synthetic_keypoints(truth)
    keypoints[NUM_GRID_POINTS] = (99999.0, 99999.0)  # a basket, wildly wrong

    result = fit_homography(keypoints)
    assert result.num_points_used == len(keypoints) - 1  # the basket was excluded
    assert result.reprojection_error_px < 1e-3           # and did not corrupt the fit


def test_round_trip_court_to_image_and_back():
    truth = np.array([[0.5, 0.05, 100.0], [0.02, 0.4, 50.0], [1e-5, 2e-5, 1.0]])
    homography = fit_homography(_synthetic_keypoints(truth))

    court = court_keypoints_2d()[:8]
    np.testing.assert_allclose(homography.image_to_court(homography.court_to_image(court)), court, atol=1e-3)


def test_inlier_ratio_and_save_load(tmp_path):
    truth = np.array([[0.5, 0.05, 100.0], [0.02, 0.4, 50.0], [1e-5, 2e-5, 1.0]])
    homography = fit_homography(_synthetic_keypoints(truth))
    assert homography.inlier_ratio == pytest.approx(1.0)

    path = tmp_path / "H.txt"
    homography.save(path)
    np.testing.assert_allclose(Homography.load(path).matrix, homography.matrix)


def test_points_projecting_to_the_horizon_become_nan_not_garbage():
    """A point whose projective w collapses to ~0 is at infinity; returning a huge
    finite number instead would silently poison downstream geometry."""
    degenerate = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    result = Homography(degenerate, 4, 4, 0.0).court_to_image(np.array([[1.0, 1.0]]))
    assert np.isnan(result).all()
