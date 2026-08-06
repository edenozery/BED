"""Hoop-centric ball-trajectory features (the trajectory-LSTM's input).

Ported from `basketball_tracking_linux/create_hoop_centric_features.py`. Each frame
becomes a 5-D vector describing where the ball is *relative to the hoop*, which is
the entire input to the cheapest and best-scoring shot classifier in the repo
(val_acc 0.928 -- see configs/models_registry.yaml). No pixels, no CNN.

    dx = (ball_x - hoop_x) / width      relative horizontal offset
    dy = (ball_y - hoop_y) / height     relative vertical offset
    d  = hypot(dx, dy)                  normalized distance to the hoop
    vx = dx[t] - dx[t-1]                horizontal velocity
    vy = dy[t] - dy[t-1]                vertical velocity

Normalizing by frame dimensions keeps values roughly in [-1, 1] and makes the
features resolution-independent.

The prototype read its ball and hoop positions from precomputed detection-log
directories that no longer exist on disk; this module instead computes features
straight from `Detection` sequences, so it composes with `bed.detection` and
`bed.tracking` rather than requiring a separate offline detection pass format.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from bed.common.detections import Detection

FEATURE_DIM = 5
DEFAULT_TARGET_FRAMES = 150


def compute_hoop_centric_features(
    ball_positions: np.ndarray,
    hoop_center: Tuple[float, float],
    width: int,
    height: int,
) -> np.ndarray:
    """Turn a (T, 2) array of ball centers into (T, 5) hoop-centric features."""
    if ball_positions.ndim != 2 or ball_positions.shape[1] < 2:
        raise ValueError(f"ball_positions must be (T, 2+), got {ball_positions.shape}")

    hoop_x, hoop_y = hoop_center
    dx = (ball_positions[:, 0] - hoop_x) / float(width)
    dy = (ball_positions[:, 1] - hoop_y) / float(height)
    d = np.sqrt(dx**2 + dy**2)

    vx = np.zeros_like(dx)
    vy = np.zeros_like(dy)
    vx[1:] = dx[1:] - dx[:-1]
    vy[1:] = dy[1:] - dy[:-1]

    return np.stack([dx, dy, d, vx, vy], axis=1).astype(np.float32)


def features_from_detections(
    ball_by_frame: Sequence[Optional[Detection]],
    hoop: Optional[Detection],
    width: int,
    height: int,
    target_frames: int = DEFAULT_TARGET_FRAMES,
) -> Optional[np.ndarray]:
    """Build a fixed-length (target_frames, 5) feature array for one clip.

    Frames without a resolved ball are carried forward from the previous known
    position (and backward for a leading gap), because the velocity terms are finite
    differences -- injecting zeros there would fabricate huge fake velocities at
    every detection gap. Returns None when the clip has no ball or no hoop at all.
    """
    if hoop is None:
        return None

    positions: List[Tuple[float, float]] = []
    last: Optional[Tuple[float, float]] = None
    for det in ball_by_frame:
        if det is not None:
            last = det.center
        if last is not None:
            positions.append(last)

    if not positions:
        return None

    # back-fill the leading gap with the first known position
    leading_gap = len(ball_by_frame) - len(positions)
    if leading_gap > 0:
        positions = [positions[0]] * leading_gap + positions

    features = compute_hoop_centric_features(
        np.asarray(positions, dtype=np.float32), hoop.center, width, height
    )
    return resample_features(features, target_frames)


def resample_features(features: np.ndarray, target_frames: int) -> np.ndarray:
    """Uniformly subsample or pad-by-repeating to exactly `target_frames` rows."""
    n = features.shape[0]
    if n == target_frames:
        return features
    if n > target_frames:
        idx = np.linspace(0, n - 1, target_frames).astype(int)
        return features[idx]
    pad = np.repeat(features[-1][None, :], target_frames - n, axis=0)
    return np.concatenate([features, pad], axis=0)


def save_feature_dataset(
    features: Sequence[np.ndarray],
    labels: Sequence[int],
    path: Path,
    clip_names: Optional[Sequence[str]] = None,
) -> None:
    """Write an .npz bundle in the layout the trajectory-LSTM trainer reads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "features": np.stack(features, axis=0).astype(np.float32),
        "labels": np.asarray(labels, dtype=np.int64),
    }
    if clip_names is not None:
        payload["clip_names"] = np.asarray(clip_names, dtype=object)
    np.savez_compressed(path, **payload)


def load_feature_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    names = data["clip_names"] if "clip_names" in data else None
    return data["features"], data["labels"], names
