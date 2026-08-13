"""Hard-cut detection, so motion analysis never runs across a camera change.

Broadcast footage cuts between cameras. Nothing downstream should read a ball's
frame-to-frame displacement across such a boundary: the ball "moves" hundreds of
pixels because the camera changed, not because anything happened on court. On
`videos/finals2025.mp4` that artefact alone fabricated several shot releases -- an
apparent 468 px ball ascent that was entirely a cut at frame 803.

The signal is very cleanly separated on this footage -- median inter-frame HSV
histogram distance 0.002, cuts above 0.35, a ~100x gap -- so a plain histogram
comparison is enough and the default threshold sits in the middle of a wide valley.

`cut_detector/cut_detector.py` in the original prototype does something more elaborate
(histogram + SSIM fusion with an adaptive per-window threshold). It is NOT ported here:
that machinery earns its keep on soft/fade transitions, and nothing in this project
needs those yet. If a video shows up where this simple version fails, port that
instead of tuning this threshold.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_CUT_THRESHOLD = 0.35


def detect_scene_cuts(
    video_path,
    threshold: float = DEFAULT_CUT_THRESHOLD,
    max_frames: Optional[int] = None,
    start_frame: int = 0,
    resize: Tuple[int, int] = (160, 90),
) -> List[int]:
    """Frame indices (relative to `start_frame`) at which a new camera shot begins.

    A cut at index `i` means frames `i-1` and `i` belong to different shots, so any
    run spanning the two is meaningless. Adjacent detections are collapsed: a hard cut
    usually trips the comparison on two consecutive frames.
    """
    cap = cv2.VideoCapture(str(Path(video_path)))
    cuts: List[int] = []
    previous = None
    index = 0
    kept = 0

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

            small = cv2.cvtColor(cv2.resize(frame, resize), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([small], [0, 1], None, [32, 32], [0, 180, 0, 256])
            hist = cv2.normalize(hist, hist).flatten()

            if previous is not None:
                distance = 1.0 - cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL)
                if distance > threshold and (not cuts or kept - cuts[-1] > 1):
                    cuts.append(kept)
            previous = hist
            kept += 1
            index += 1
    finally:
        cap.release()

    return cuts


def segments(num_frames: int, scene_cuts: Sequence[int] = ()) -> List[Tuple[int, int]]:
    """Split [0, num_frames) into half-open [start, end) runs between cuts."""
    bounds = [0] + [c for c in sorted(scene_cuts) if 0 < c < num_frames] + [num_frames]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def split_by_cuts(values: np.ndarray, scene_cuts: Sequence[int] = ()):
    """Yield `(start, slice_of_values)` per shot, for per-segment derivatives."""
    for start, end in segments(len(values), scene_cuts):
        yield start, values[start:end]
