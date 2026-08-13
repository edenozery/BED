"""Robust per-frame rim position from the cached basket-detector boxes.

`shot_detection_cache_basket/boxes/*.npz` holds one rim box per **source** frame for
every clip in the made/missed pool (verified: 2002/2002 present, rows align 1:1 with
source frames, coordinates in full 1280x720 space).

Those raw boxes cannot be used directly as crop centres. Two problems, both measured on
this pool:

* **The camera pans.** Smoothed rim x travels a median of 176 px within a clip, 491 px at
  p90. A single held position -- what `build_hoop_features._pick_hoop` computes, taking the
  most-confident box for the whole clip -- is badly wrong on the moving-camera tail.
* **The detector switches hoops and produces outliers.** Cropping on the raw per-frame box
  would inject spurious motion into the clip, exactly the artefact
  `bed.data_prep.crop_clips` is written to avoid.

So the rim is tracked per frame, then cleaned: interpolate over misses, reject points far
from a rolling median, re-interpolate, and finally smooth. On a static camera this
degenerates to the held position (measured delta 4-6 px), so it is never worse.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

#: Rolling-median window (source frames at 60 fps) used to find outliers.
DEFAULT_MEDIAN_WINDOW = 41
#: A box further than this from the rolling median is treated as a different hoop.
DEFAULT_MAX_DEVIATION_PX = 120.0
#: Final moving-average width, to stop the crop jittering frame to frame.
DEFAULT_SMOOTH_WINDOW = 15
#: Above this outlier fraction the clip's rim track is not trustworthy.
DEFAULT_UNSTABLE_OUTLIER_FRAC = 0.20


@dataclass
class RimTrack:
    """Cleaned rim centre per source frame, plus quality flags."""

    centres: np.ndarray  # (num_frames, 2) float
    outlier_fraction: float
    detected_fraction: float
    travel_px: float  # p95 - p5 of x, i.e. how far the camera panned

    @property
    def unstable(self) -> bool:
        return self.outlier_fraction > DEFAULT_UNSTABLE_OUTLIER_FRAC or self.detected_fraction < 0.5

    def at(self, frame: int) -> Tuple[float, float]:
        idx = int(np.clip(frame, 0, len(self.centres) - 1))
        return float(self.centres[idx, 0]), float(self.centres[idx, 1])


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    return np.array([
        np.median(values[max(0, i - half):min(len(values), i + half + 1)])
        for i in range(len(values))
    ])


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) <= window:
        return values
    kernel = np.ones(window) / window
    out = np.convolve(values, kernel, mode="same")
    # convolve tapers the ends toward zero; hold the first/last valid value instead
    half = window // 2
    out[:half] = out[half]
    out[-half:] = out[-half - 1]
    return out


def rim_track_from_boxes(
    boxes: np.ndarray,
    median_window: int = DEFAULT_MEDIAN_WINDOW,
    max_deviation_px: float = DEFAULT_MAX_DEVIATION_PX,
    smooth_window: int = DEFAULT_SMOOTH_WINDOW,
) -> Optional[RimTrack]:
    """Clean a `(num_frames, 5)` array of `[x1, y1, x2, y2, conf]` into a rim track.

    Returns None when there are too few detections to interpolate from.
    """
    if boxes.ndim != 2 or boxes.shape[1] < 5 or len(boxes) == 0:
        return None

    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    detected = boxes[:, 4] > 0
    if detected.sum() < 3:
        return None

    idx = np.arange(len(cx))
    cx = np.interp(idx, idx[detected], cx[detected])
    cy = np.interp(idx, idx[detected], cy[detected])

    deviation = np.hypot(cx - _rolling_median(cx, median_window),
                         cy - _rolling_median(cy, median_window))
    outliers = deviation > max_deviation_px
    if outliers.any() and (~outliers).sum() >= 3:
        cx = np.interp(idx, idx[~outliers], cx[~outliers])
        cy = np.interp(idx, idx[~outliers], cy[~outliers])

    cx, cy = _smooth(cx, smooth_window), _smooth(cy, smooth_window)
    travel = float(np.percentile(cx, 95) - np.percentile(cx, 5))

    return RimTrack(
        centres=np.stack([cx, cy], axis=1),
        outlier_fraction=float(outliers.mean()),
        detected_fraction=float(detected.mean()),
        travel_px=travel,
    )


def box_path(boxes_root: Path, class_dir: str, stem: str) -> Path:
    """Cache filename for a clip: the prototype flattened the source path into the stem."""
    return Path(boxes_root) / f"datasets_shot_vs_noshot_clips_{class_dir}_{stem}.npz"


def load_rim_track(boxes_root: Path, class_dir: str, stem: str, **kwargs) -> Optional[RimTrack]:
    path = box_path(boxes_root, class_dir, stem)
    if not path.exists():
        return None
    with np.load(path) as data:
        if "boxes" not in data:
            return None
        return rim_track_from_boxes(np.asarray(data["boxes"], dtype=float), **kwargs)
