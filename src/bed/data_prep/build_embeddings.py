"""Cache per-frame ResNet-18 embeddings of ball crops, for ResNet-LSTM training.

This is the one-time expensive pass. For each clip: detect the ball frame by frame,
crop around it, and run a **frozen ImageNet ResNet-18** to get a 512-D vector per
frame, resampled to a fixed length. The result is a small `.npy` per clip that
training then reads instead of decoding video and running a CNN every epoch --
which is what turns a multi-hour training run into a seconds-long one, and makes
hyperparameter search practical at all.

Two deliberate choices:

- **Stock ImageNet weights, not the existing checkpoint's ResNet.** Initializing
  from the deployed model would seed a "fresh" retrain with weights fitted on the
  same (leakage-prone) data, quietly contaminating the comparison.
- **Frozen backbone.** Caching embeddings means the ResNet cannot be fine-tuned, so
  this cannot reproduce the prototype's freeze-then-unfreeze schedule, which may
  well score higher. The trade is deliberate: frozen features make the LSTM
  hyperparameter search cheap, and an honest tuned-frozen number is more useful
  right now than an untuned fine-tuned one.

Resumable by design: clips whose `.npy` already exists are skipped, so a run that
dies partway through can simply be restarted.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
EMBEDDING_DIM = 512
DEFAULT_TARGET_FRAMES = 150


def _frozen_resnet(device: str):
    import torch.nn as nn
    from torchvision import models

    resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone = nn.Sequential(*list(resnet.children())[:-1])  # -> (B, 512, 1, 1)
    backbone.eval().to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return backbone


def build_embedding_cache(
    clips_root: Path,
    cache_dir: Path,
    class_dirs: Sequence[Tuple[str, int]] = (("no_shot", 0), ("shot", 1)),
    target_frames: int = DEFAULT_TARGET_FRAMES,
    frame_stride: int = 2,
    batch_size: int = 32,
    limit: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, int]:
    """Detect the ball and cache ResNet embeddings for every clip.

    Writes `<cache_dir>/<class_dir>/<clip_stem>.npy`, each of shape
    (target_frames, 512), plus a `labels.csv` index mapping clip -> label.
    """
    import cv2
    import torch

    from bed.common.config import resolve_device
    from bed.data_prep.embeddings import crop_ball_context, preprocess_crop, sample_to_length
    from bed.detection.ball import BallDetector

    device = resolve_device(device)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # untiled: these clips are already cropped tight, where tiling costs ~10x for
    # roughly the same hit rate (see bed.data_prep.build_hoop_features)
    detector = BallDetector(tiled=False)
    backbone = _frozen_resnet(device)

    written = skipped = failed = 0
    index: List[Tuple[str, str, int]] = []
    started = time.time()

    for dirname, label in class_dirs:
        directory = Path(clips_root) / dirname
        if not directory.is_dir():
            logger.warning("missing class directory %s; skipping", directory)
            continue
        (cache_dir / dirname).mkdir(parents=True, exist_ok=True)

        clips = sorted(p for p in directory.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
        if limit is not None:
            clips = clips[:limit]
        logger.info("%s: %d clips (label %d)", dirname, len(clips), label)

        for position, clip_path in enumerate(clips, 1):
            out_path = cache_dir / dirname / f"{clip_path.stem}.npy"
            index.append((dirname, clip_path.stem, label))

            if out_path.exists():
                skipped += 1
                continue

            try:
                embeddings = _embed_clip(
                    clip_path, detector, backbone, device, target_frames,
                    frame_stride, batch_size, cv2, torch,
                    crop_ball_context, preprocess_crop, sample_to_length,
                )
            except Exception as exc:  # noqa: BLE001 - one bad clip must not kill a 7h run
                logger.warning("failed on %s: %s", clip_path.name, exc)
                failed += 1
                continue

            if embeddings is None:
                failed += 1
                continue

            np.save(out_path, embeddings)
            written += 1

            if position % 50 == 0:
                rate = (time.time() - started) / max(written, 1)
                logger.info(
                    "  %s %d/%d | written=%d skipped=%d failed=%d | %.1fs/clip",
                    dirname, position, len(clips), written, skipped, failed, rate,
                )

    index_path = cache_dir / "labels.csv"
    with open(index_path, "w") as f:
        f.write("class_dir,clip,label\n")
        for dirname, stem, label in index:
            f.write(f"{dirname},{stem},{label}\n")

    logger.info(
        "done in %.1f min: %d written, %d already cached, %d failed -> %s",
        (time.time() - started) / 60, written, skipped, failed, cache_dir,
    )
    return {"written": written, "skipped": skipped, "failed": failed, "total": len(index)}


def _embed_clip(
    clip_path, detector, backbone, device, target_frames, frame_stride, batch_size,
    cv2, torch, crop_ball_context, preprocess_crop, sample_to_length,
) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None

    crops: List["torch.Tensor"] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % frame_stride == 0:
            ball = detector.detect_best(frame, frame_idx=index)
            crops.append(preprocess_crop(crop_ball_context(frame, ball)))
        index += 1
    cap.release()

    if not crops:
        return None

    vectors: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            batch = torch.stack(crops[start : start + batch_size]).to(device)
            feats = backbone(batch).flatten(1)  # (B, 512)
            vectors.extend(feats.cpu().numpy().astype(np.float32))

    return sample_to_length(vectors, target_frames, dim=EMBEDDING_DIM)


def load_embedding_cache(cache_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    """Load every cached clip into (features, labels, paths).

    Entries listed in `labels.csv` but missing on disk are skipped, so a partially
    built cache is still usable.
    """
    cache_dir = Path(cache_dir)
    index_path = cache_dir / "labels.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"no labels.csv in {cache_dir}; run build_embedding_cache first")

    features, labels, paths = [], [], []
    with open(index_path) as f:
        next(f)  # header
        for line in f:
            dirname, stem, label = line.strip().split(",")
            path = cache_dir / dirname / f"{stem}.npy"
            if not path.exists():
                continue
            features.append(np.load(path))
            labels.append(int(label))
            # the ORIGINAL clip path shape, so ID-proximity grouping can namespace by class
            paths.append(Path(dirname) / f"{stem}.mp4")

    if not features:
        raise RuntimeError(f"cache at {cache_dir} contains no usable clips")
    return np.stack(features), np.asarray(labels, dtype=np.int64), paths
