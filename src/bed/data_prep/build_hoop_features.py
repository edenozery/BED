"""Build the hoop-centric feature dataset from raw clips.

This is the missing regeneration step for the trajectory-LSTM: its training set
(`datasets/shot_vs_noshot_clips/hoop_centric_features/`) was never on disk during
the reorg, and the prototype's generator read from precomputed detection-log
directories that are also gone. This rebuilds it from the raw clips instead, using
the package's own detectors.

Cost is the reason it's a separate, explicit step rather than something the trainer
does implicitly: ball and rim detection each run at roughly 40 ms/frame on this
machine, and the full shot/no_shot set is ~3400 clips of ~300 frames. Run with a
`limit` first to sanity-check the output before committing to the whole set.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bed.common.detections import Detection
from bed.data_prep.hoop_features import (
    DEFAULT_TARGET_FRAMES,
    features_from_detections,
    save_feature_dataset,
)

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")

#: The rim/basket class in the multi-class detector used for hoop location.
RIM_CLASS_CANDIDATES = ("rim", "basket", "hoop")


def _pick_hoop(detections: Sequence[Detection]) -> Optional[Detection]:
    """Most confident rim detection across the whole clip.

    The rim is static, so one good detection anywhere in the clip locates it for
    every frame -- far cheaper and more robust than requiring a per-frame detection,
    which is what made the prototype's version fail on clips where the rim is
    briefly occluded by players.
    """
    return max(detections, key=lambda d: d.conf) if detections else None


def build_hoop_feature_dataset(
    clips_root: Path,
    output: Path,
    class_dirs: Sequence[Tuple[str, int]] = (("no_shot", 0), ("shot", 1)),
    target_frames: int = DEFAULT_TARGET_FRAMES,
    limit: Optional[int] = None,
    frame_stride: int = 2,
    rim_probe_frames: int = 10,
    tiled_ball_detection: bool = False,
    rim_detector_name: str = "rim_detector",
) -> Dict[str, int]:
    """Detect ball + rim per clip and write a feature .npz.

    Three levers on runtime, which detection completely dominates:

    - `frame_stride` subsamples frames before ball detection (the prototype used 2).
    - `rim_probe_frames` bounds rim detection: the hoop doesn't move within a clip,
      so probing a handful of frames and keeping the most confident hit is
      equivalent to probing every frame and far cheaper.
    - `tiled_ball_detection` defaults to **off** here, unlike `BallDetector`'s own
      default. Tiling exists because a ball is tiny in a full broadcast frame, but
      these training clips are already cropped tight, so a single whole-frame pass
      finds the ball about as often at roughly 6x the speed. Turn it on for
      full-resolution source footage.
    """
    import cv2

    from bed.common.registry import ModelRegistry
    from bed.detection.ball import BallDetector
    from bed.detection.yolo_backend import TiledYoloDetector

    ball_detector = BallDetector(tiled=tiled_ball_detection)

    registry = ModelRegistry()
    try:
        rim_entry = registry.get("detection", rim_detector_name)
        # Untiled: the rim is a large, high-contrast object that a single
        # whole-frame pass finds reliably, unlike the ball (which is why the ball
        # detector tiles by default). Tiling here multiplied cost ~6x for no benefit.
        rim_detector = TiledYoloDetector(weights=str(rim_entry.path), tiled=False)
        rim_class_ids = _resolve_rim_class_ids(rim_detector)
    except KeyError as exc:
        raise KeyError(
            f"No '{rim_detector_name}' entry in configs/models_registry.yaml. "
            "The trajectory-LSTM needs a rim/basket detector to compute hoop-relative "
            "features; add one pointing at a basket-capable checkpoint."
        ) from exc

    features: List[np.ndarray] = []
    labels: List[int] = []
    names: List[str] = []
    skipped = 0

    for dirname, label in class_dirs:
        directory = Path(clips_root) / dirname
        if not directory.is_dir():
            logger.warning("missing class directory %s; skipping", directory)
            continue

        clips = sorted(p for p in directory.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
        if limit is not None:
            clips = clips[:limit]
        logger.info("%s: %d clips (label %d)", dirname, len(clips), label)

        for i, clip_path in enumerate(clips, 1):
            result = _process_clip(
                clip_path, ball_detector, rim_detector, rim_class_ids,
                target_frames, frame_stride, rim_probe_frames, cv2,
            )
            if result is None:
                skipped += 1
                continue
            features.append(result)
            labels.append(label)
            names.append(clip_path.stem)
            if i % 25 == 0:
                logger.info("  %s %d/%d (%d skipped so far)", dirname, i, len(clips), skipped)

    if not features:
        raise RuntimeError(
            "No clips produced features -- every clip lacked either a ball or a rim detection. "
            "Check the detectors resolve and that clips_root points at clip subdirectories."
        )

    save_feature_dataset(features, labels, Path(output), names)
    logger.info("wrote %d clips (%d skipped) -> %s", len(features), skipped, output)
    return {"written": len(features), "skipped": skipped}


def _resolve_rim_class_ids(detector) -> Sequence[int]:
    """Find which class ids of a multi-class detector correspond to the rim."""
    names = getattr(detector.model, "names", {}) or {}
    ids = [i for i, name in names.items() if str(name).lower() in RIM_CLASS_CANDIDATES]
    if not ids:
        raise ValueError(
            f"Rim detector exposes classes {list(names.values())}, none matching "
            f"{RIM_CLASS_CANDIDATES}. Point rim_detector at a basket-capable checkpoint."
        )
    return ids


def _process_clip(
    clip_path: Path,
    ball_detector,
    rim_detector,
    rim_class_ids: Sequence[int],
    target_frames: int,
    frame_stride: int,
    rim_probe_frames: int,
    cv2,
) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logger.warning("could not open %s", clip_path)
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # frames to probe for the (static) rim, spread across the clip so a transient
    # occlusion at one moment doesn't cost us the hoop location entirely
    sampled = max(1, total // max(frame_stride, 1))
    probe_every = max(1, sampled // max(rim_probe_frames, 1))

    ball_by_frame: List[Optional[Detection]] = []
    rim_detections: List[Detection] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_stride == 0:
            position = len(ball_by_frame)
            ball_by_frame.append(ball_detector.detect_best(frame, frame_idx=position))
            if position % probe_every == 0 and len(rim_detections) < rim_probe_frames * 4:
                rim_detections.extend(
                    d for d in rim_detector.detect(frame, frame_idx=idx) if d.cls in rim_class_ids
                )
        idx += 1
    cap.release()

    hoop = _pick_hoop(rim_detections)
    if hoop is None or not any(d is not None for d in ball_by_frame):
        return None
    return features_from_detections(ball_by_frame, hoop, width, height, target_frames)
