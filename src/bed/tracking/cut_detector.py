"""Scene-cut (hard camera cut) detection for broadcast video.

Ported from the original prototype's `cut_detector/cut_detector.py` (which existed
as a byte-for-byte duplicate in `basketball_tracking_linux/` -- deduped here). Fuses
an HSV color-histogram difference with 1-SSIM structural difference into a single
z-normalized score, then flags cuts via an adaptive sliding-window threshold. Used by
`offline_dp_strategy.OfflineDPTracker` to reset tracking at cuts, since a ball
trajectory that "jumps" across a camera cut is not a real motion event.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def _compute_hist(frame_hsv: np.ndarray, hist_size: Tuple[int, int, int] = (32, 32, 32)) -> np.ndarray:
    h_bins, s_bins, v_bins = hist_size
    hist = cv2.calcHist([frame_hsv], [0, 1, 2], None, [h_bins, s_bins, v_bins], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def detect_cuts(
    video_path: str,
    alpha: float = 0.3,
    beta: float = 0.7,
    k: float = 2.5,
    resize: Tuple[int, int] = (224, 126),
    window_sec: float = 1.0,
    min_ssim_diff: float = 0.3,
) -> List[int]:
    """Detect hard cut frame indices in a video.

    Args:
        video_path: path to the input video.
        alpha: weight for the histogram-difference term.
        beta: weight for the (1-SSIM) structural-difference term.
        k: adaptive-threshold multiplier (mean + k*std over a sliding window).
        resize: frame size used for the (cheap) difference computation.
        window_sec: sliding-window size, in seconds, for the adaptive threshold.
        min_ssim_diff: minimum raw (non-normalized) SSIM difference to qualify as a cut
            candidate, in addition to clearing the adaptive threshold.

    Returns:
        Sorted list of frame indices where a cut occurs (local maxima of the fused
        score, merged if within 0.5s of each other).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    win = int(max(3, window_sec * fps))

    prev_gray = None
    prev_hist = None
    d_hist, d_ssim = [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, resize)
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        hist = _compute_hist(hsv)

        if prev_gray is not None:
            d_hist.append(float(np.sum(np.abs(hist - prev_hist))))
            d_ssim.append(1.0 - float(ssim(prev_gray, gray, data_range=255)))

        prev_gray, prev_hist = gray, hist

    cap.release()

    if not d_hist:
        return []

    d_hist_arr, d_ssim_arr = np.array(d_hist), np.array(d_ssim)
    d_hist_n = (d_hist_arr - d_hist_arr.mean()) / (d_hist_arr.std() + 1e-8)
    d_ssim_n = (d_ssim_arr - d_ssim_arr.mean()) / (d_ssim_arr.std() + 1e-8)
    score = alpha * d_hist_n + beta * d_ssim_n

    candidates = []
    for t in range(len(score)):
        start, end = max(0, t - win), min(len(score), t + win + 1)
        local = score[start:end]
        threshold = local.mean() + k * (local.std() + 1e-8)
        if score[t] > threshold and d_ssim_arr[t] > min_ssim_diff:
            candidates.append(t)

    final_cuts: List[int] = []
    merge_frames = int(0.5 * fps)
    last_kept = -10**9
    for t in candidates:
        left, right = max(0, t - 1), min(len(score) - 1, t + 1)
        if not (score[t] >= score[left] and score[t] >= score[right]):
            continue
        if final_cuts and (t - last_kept) <= merge_frames:
            if score[t] > score[last_kept]:
                final_cuts[-1] = t
                last_kept = t
        else:
            final_cuts.append(t)
            last_kept = t

    # difference at index t corresponds to the transition into frame t+1
    return [t + 1 for t in final_cuts]
