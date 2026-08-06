"""KaliCalib-based court calibrator: frame -> court/image homography."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from bed.calibration.homography import Homography, fit_homography
from bed.calibration.kalicalib import KaliCalibKeypointDetector

logger = logging.getLogger(__name__)


class KaliCalibCalibrator:
    """Detect court keypoints with KaliCalib, then fit a planar homography.

    `ransac_threshold_px` is loose (20px) by default on purpose: the keypoint
    heatmaps are produced at quarter resolution, so a peak carries roughly +/-8px of
    quantization error at 1080p before any model error. A tighter 10px threshold
    rejects most genuinely-correct points -- measured on real broadcast footage,
    10px kept 26% of detections as inliers, 20px kept 40%, 40px kept 71%.
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: Optional[str] = None,
        min_keypoint_confidence: float = 0.5,
        ransac_threshold_px: float = 20.0,
        min_inliers: int = 8,
    ):
        self.detector = KaliCalibKeypointDetector(checkpoint=checkpoint, device=device)
        self.min_keypoint_confidence = min_keypoint_confidence
        self.ransac_threshold_px = ransac_threshold_px
        self.min_inliers = min_inliers

    def calibrate(self, frame: np.ndarray) -> Optional[Homography]:
        keypoints = self.detector.detect(frame, min_confidence=self.min_keypoint_confidence)
        homography = fit_homography(keypoints, ransac_threshold_px=self.ransac_threshold_px)

        if homography is None:
            logger.warning("too few court keypoints detected (%d) to fit a homography", len(keypoints))
            return None
        if homography.num_inliers < self.min_inliers:
            logger.warning(
                "homography rejected: only %d inliers from %d keypoints (min %d)",
                homography.num_inliers, homography.num_points_used, self.min_inliers,
            )
            return None
        return homography
