"""Fit and apply a court<->image homography.

A homography is only valid for points on a single plane, which is why only the 91
on-court grid keypoints are used and the two basket centres (305cm above the floor)
are dropped -- including them would bias the fit and quietly degrade every projection.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from bed.calibration.court import court_keypoints_2d, is_planar_keypoint

MIN_POINTS_FOR_HOMOGRAPHY = 4


@dataclass
class Homography:
    """Maps court coordinates (cm) to image pixels."""

    matrix: np.ndarray          # 3x3, court -> image
    num_points_used: int
    num_inliers: int
    reprojection_error_px: float

    @property
    def inlier_ratio(self) -> float:
        return self.num_inliers / self.num_points_used if self.num_points_used else 0.0

    def court_to_image(self, points: np.ndarray) -> np.ndarray:
        return _apply(self.matrix, points)

    def image_to_court(self, points: np.ndarray) -> np.ndarray:
        return _apply(np.linalg.inv(self.matrix), points)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, self.matrix)

    @staticmethod
    def load(path: Path) -> "Homography":
        matrix = np.loadtxt(path)
        return Homography(matrix=matrix, num_points_used=0, num_inliers=0, reprojection_error_px=float("nan"))


def _apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    projected = homogeneous @ matrix.T
    # guard against division by ~0 for points projecting to the horizon
    w = np.where(np.abs(projected[:, 2:3]) < 1e-12, np.nan, projected[:, 2:3])
    return projected[:, :2] / w


def fit_homography(
    image_keypoints: Dict[int, Tuple[float, float]],
    ransac_threshold_px: float = 10.0,
) -> Optional[Homography]:
    """Fit court->image homography from detected keypoints, keyed by court index.

    Returns None when too few planar keypoints were detected, rather than returning
    a garbage matrix from a degenerate fit.
    """
    import cv2

    court_points = court_keypoints_2d()
    pairs = [(idx, xy) for idx, xy in image_keypoints.items() if is_planar_keypoint(idx)]
    if len(pairs) < MIN_POINTS_FOR_HOMOGRAPHY:
        return None

    src = np.array([court_points[idx] for idx, _ in pairs], dtype=np.float64)
    dst = np.array([xy for _, xy in pairs], dtype=np.float64)

    matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_threshold_px)
    if matrix is None:
        return None

    mask = mask.ravel().astype(bool)
    projected = _apply(matrix, src)
    errors = np.linalg.norm(projected - dst, axis=1)
    inlier_error = float(np.nanmean(errors[mask])) if mask.any() else float("nan")

    return Homography(
        matrix=matrix,
        num_points_used=len(pairs),
        num_inliers=int(mask.sum()),
        reprojection_error_px=inlier_error,
    )


def project_to_court(homography: Homography, image_points: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Project image points (e.g. player foot positions) onto court coordinates."""
    return homography.image_to_court(np.asarray(image_points, dtype=np.float64))
