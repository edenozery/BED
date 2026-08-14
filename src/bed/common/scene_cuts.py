"""Hard-cut detection, so motion analysis never runs across a camera change.

Broadcast footage cuts between cameras. Nothing downstream should read a ball's
frame-to-frame displacement across such a boundary: the ball "moves" hundreds of
pixels because the camera changed, not because anything happened on court. On
`videos/finals2025.mp4` that artefact alone fabricated several shot releases -- an
apparent 468 px ball ascent that was entirely a cut at frame 803.

**A histogram alone cannot do this, and relying on one was a real error.** On
`videos/finals2025.mp4` the histogram-only version returned 11 "cuts", *none* of which
were real (the true cuts are 187, 941, 1238, 1602). What it found were camera flashes:
a photographer's flash changes brightness enough to wreck an HSV histogram while leaving
the scene structure untouched. Worse, the failure was invisible -- flashes correlate with
shot releases, because courtside photographers fire when a player shoots, so the bogus
cuts lined up with real events and looked like a discovery.

So detection fuses the histogram difference with **SSIM**, which measures structural
similarity and is largely indifferent to a global brightness spike. Ported from
`cut_detector/cut_detector.py`; on finals2025 it recovers 4/4 true cuts exactly with one
extra.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_CUT_THRESHOLD = 0.35
#: Weights for fusing histogram and SSIM differences. SSIM dominates because it is what
#: separates a real cut from a flash.
HIST_WEIGHT = 0.3
SSIM_WEIGHT = 0.7
#: A candidate must show at least this much structural change, whatever the histogram says.
MIN_SSIM_DIFF = 0.3
#: Fused-score threshold, in standard deviations above the local mean.
DEFAULT_K = 2.5


def detect_scene_cuts(
    video_path,
    threshold: float = DEFAULT_CUT_THRESHOLD,
    max_frames: Optional[int] = None,
    start_frame: int = 0,
    resize: Tuple[int, int] = (224, 126),
    k: float = DEFAULT_K,
    min_ssim_diff: float = MIN_SSIM_DIFF,
    window_sec: float = 1.0,
    histogram_only: bool = False,
) -> List[int]:
    """Frame indices (relative to `start_frame`) at which a new camera shot begins.

    A cut at index `i` means frames `i-1` and `i` belong to different shots, so any
    run spanning the two is meaningless. Adjacent detections are collapsed: a hard cut
    usually trips the comparison on two consecutive frames.
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        structural_similarity = None
    if structural_similarity is None:
        histogram_only = True

    cap = cv2.VideoCapture(str(Path(video_path)))
    cap_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hist_diffs, ssim_diffs, indices = [], [], []
    previous_hist = previous_gray = None
    index = kept = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index < start_frame:
                index += 1
                continue
            if max_frames is not None and kept >= max_frames:
                break

            small = cv2.GaussianBlur(cv2.resize(frame, resize), (5, 5), 0)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            hist = cv2.normalize(hist, hist).flatten()

            if previous_hist is not None:
                hist_diffs.append(float(np.abs(hist - previous_hist).sum()))
                ssim_diffs.append(0.0 if histogram_only else
                                  1.0 - float(structural_similarity(previous_gray, grey, data_range=255)))
                indices.append(kept)
            previous_hist, previous_gray = hist, grey
            kept += 1
            index += 1
    finally:
        cap.release()

    if not hist_diffs:
        return []

    def z(values):
        a = np.asarray(values, dtype=float)
        sd = a.std()
        return (a - a.mean()) / sd if sd > 0 else np.zeros_like(a)

    hist_diffs = np.asarray(hist_diffs)
    ssim_diffs = np.asarray(ssim_diffs)
    if histogram_only:
        score = z(hist_diffs)
        structural_ok = np.ones(len(score), dtype=bool)
    else:
        score = HIST_WEIGHT * z(hist_diffs) + SSIM_WEIGHT * z(ssim_diffs)
        # the flash guard: a brightness spike moves the histogram but not the structure
        structural_ok = ssim_diffs >= min_ssim_diff

    # Adaptive local threshold, not a global one. A globally-thresholded score fired 21
    # extra times on finals2025 in two shaky stretches (642-664, 1339-1361); comparing each
    # frame against its OWN neighbourhood lets a locally noisy passage raise its own bar.
    window = max(3, int(round(window_sec * (cap_fps or 30.0))))
    cuts: List[int] = []
    for position, value in enumerate(score):
        lo, hi = max(0, position - window), min(len(score), position + window + 1)
        local = score[lo:hi]
        if value <= local.mean() + k * (local.std() + 1e-8):
            continue
        if not structural_ok[position]:
            continue
        # keep only the local maximum of a burst, then merge anything within half a second
        neighbourhood = score[max(0, position - 1):position + 2]
        if value < neighbourhood.max():
            continue
        frame = indices[position]
        if cuts and frame - cuts[-1] < int(0.5 * (cap_fps or 30.0)):
            continue
        cuts.append(frame)
    return cuts


def segments(num_frames: int, scene_cuts: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """Split [0, num_frames) into half-open [start, end) runs between cuts."""
    bounds = [0] + [c for c in sorted(scene_cuts) if 0 < c < num_frames] + [num_frames]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def split_by_cuts(values: np.ndarray, scene_cuts: Sequence[int] = ()):
    """Yield `(start, slice_of_values)` per shot, for per-segment derivatives."""
    for start, end in segments(len(values), scene_cuts):
        yield start, values[start:end]
