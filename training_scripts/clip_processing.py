#!/usr/bin/env python3
"""
Utility helpers for caching clip-level boxes and embeddings used by the training scripts.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch

from bed_pipeline.pipeline import (
    DetectionInfo,
    ShotDetectorResNetLSTM,
    apply_tracking,
    crop_ball,
    detect_ball,
    extract_embeddings,
    load_yolo,
    preprocess_crop,
    sample_to_length,
    select_device,
)

VIDEO_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv"]


REPO_ROOT = Path(__file__).resolve().parent.parent


def chunked_iterable(items: Iterable, chunk_size: int):
    chunk = []
    for item in items:
        chunk.append(item)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def sanitize_cache_path(cache_root: Path, clip_path: Path) -> Path:
    """Create deterministic cache path for a clip."""
    try:
        relative = clip_path.relative_to(REPO_ROOT)
    except ValueError:
        relative = clip_path
    parts = relative.parts
    sanitized = "_".join(parts)
    return cache_root / sanitized


def embeddings_cache_path(cache_dir: Path, clip_path: Path) -> Path:
    cache_dir = cache_dir / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return sanitize_cache_path(cache_dir, clip_path).with_suffix(".npy")


def load_cached_embeddings(clip_path: Path, cache_dir: Path) -> Optional[np.ndarray]:
    cache_path = embeddings_cache_path(cache_dir, clip_path)
    if cache_path.exists():
        return np.load(cache_path)
    return None


def clip_has_cached_embeddings(clip_path: Path, cache_dir: Path) -> bool:
    return embeddings_cache_path(cache_dir, clip_path).exists()


def list_video_clips(directory: Path) -> List[Path]:
    clips = []
    for ext in VIDEO_EXTENSIONS:
        clips.extend(sorted(directory.rglob(f"*{ext}")))
    return clips


def ensure_boxes_cache(
    clip_path: Path,
    yolo,
    resnet: ShotDetectorResNetLSTM,
    device: torch.device,
    context: float,
    crop_size: int,
    conf_thres: float,
    cache_dir: Path,
    tracking_mode: str,
    tracking_window: float,
    tracking_interp_gap: float,
    tracking_similarity_threshold: float,
) -> Optional[np.ndarray]:
    cache_root = cache_dir / "boxes"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = sanitize_cache_path(cache_root, clip_path).with_suffix(".npz")
    if cache_path.exists():
        data = np.load(cache_path)
        return data["boxes"]

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logging.warning("Cannot open clip %s for detection", clip_path)
        return None

    detection_info: List[DetectionInfo] = []
    frame_idx = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    while frame_idx < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        box = detect_ball(yolo, frame, conf_thres)
        embedding = None
        if box is not None:
            crop = crop_ball(frame, box, context=context, out_size=crop_size)
            crop_tensor = preprocess_crop(crop)
            with torch.no_grad():
                feat = resnet.resnet(crop_tensor.unsqueeze(0).to(device))
            embedding = feat.view(-1).cpu().numpy().astype(np.float32)
        detection_info.append(
            DetectionInfo(
                frame_idx=frame_idx,
                box=box,
                embedding=embedding,
                conf=box[4] if box is not None else 0.0,
            )
        )
        frame_idx += 1

    cap.release()
    if not detection_info:
        logging.warning("Clip %s produced no detections", clip_path)
        return None

    boxes, _, _, _ = apply_tracking(
        detection_info,
        fps=fps,
        mode=tracking_mode,
        window_sec=tracking_window,
        interp_gap_sec=tracking_interp_gap,
        similarity_threshold=tracking_similarity_threshold,
    )

    boxes_arr = np.full((len(boxes), 5), np.nan, dtype=np.float32)
    for i, box in enumerate(boxes):
        if box is not None:
            boxes_arr[i] = np.array(box, dtype=np.float32)

    np.savez(cache_path, boxes=boxes_arr)
    return boxes_arr


def load_or_compute_embeddings(
    clip_path: Path,
    resnet: ShotDetectorResNetLSTM,
    device: torch.device,
    cache_dir: Path,
    context: float,
    crop_size: int,
    target_frames: int,
    boxes: np.ndarray,
) -> Optional[np.ndarray]:
    cache_path = embeddings_cache_path(cache_dir, clip_path)
    if cache_path.exists():
        return np.load(cache_path)

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logging.warning("Cannot open clip %s for cropping", clip_path)
        return None

    crops = []
    last_tensor = None
    last_box: Optional[Tuple[int, int, int, int, float]] = None
    idx = 0
    total_frames = int(boxes.shape[0])
    while idx < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        box_array = boxes[idx]
        box = None
        if not np.isnan(box_array).all():
            box = (
                int(box_array[0]),
                int(box_array[1]),
                int(box_array[2]),
                int(box_array[3]),
                float(box_array[4]),
            )
        crop = crop_ball(
            frame,
            box,
            context=context,
            out_size=crop_size,
            fallback_box=last_box,
        )
        if box is not None:
            last_box = box
        crop_tensor = preprocess_crop(crop)
        if crop_tensor is None and last_tensor is not None:
            crop_tensor = last_tensor
        elif crop_tensor is None:
            fallback = crop_ball(frame, None, context=context, out_size=crop_size)
            crop_tensor = preprocess_crop(fallback)
        crops.append(crop_tensor)
        last_tensor = crop_tensor
        idx += 1

    cap.release()
    if not crops:
        logging.warning("Clip %s yielded no crops", clip_path)
        return None

    embeddings = extract_embeddings(resnet, crops, device)
    sampled = sample_to_length(embeddings, target_frames)
    sampled = sampled.astype(np.float32)
    np.save(cache_path, sampled)
    return sampled


@dataclass
class PreprocessConfig:
    yolo_weights: Path
    device: str
    context: float
    crop_size: int
    confidence: float
    tracking_mode: str
    tracking_window: float
    tracking_interp_gap: float
    tracking_similarity_threshold: float
    target_frames: int
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.3


def process_clip_chunk(
    clip_paths: List[Path],
    cache_dir: Path,
    config: PreprocessConfig,
    chunk_id: int,
    total_chunks: int,
) -> List[Tuple[Path, bool]]:
    logging.info(
        "Worker chunk %d/%d processing %d clip(s)",
        chunk_id,
        total_chunks,
        len(clip_paths),
    )
    device = select_device(config.device)
    yolo = load_yolo(config.yolo_weights, device)
    resnet = ShotDetectorResNetLSTM(
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )
    resnet.to(device)
    resnet.eval()
    for param in resnet.resnet.parameters():
        param.requires_grad = False

    chunk_results: List[Tuple[Path, bool]] = []
    fps = None
    for clip in clip_paths:
        if clip_has_cached_embeddings(clip, cache_dir):
            logging.debug("Skipping already cached clip %s", clip)
            chunk_results.append((clip, True))
            continue
        boxes = ensure_boxes_cache(
            clip,
            yolo,
            resnet,
            device,
            context=config.context,
            crop_size=config.crop_size,
            conf_thres=config.confidence,
            cache_dir=cache_dir,
            tracking_mode=config.tracking_mode,
            tracking_window=config.tracking_window,
            tracking_interp_gap=config.tracking_interp_gap,
            tracking_similarity_threshold=config.tracking_similarity_threshold,
        )
        if boxes is None:
            chunk_results.append((clip, False))
            continue
        emb = load_or_compute_embeddings(
            clip,
            resnet,
            device,
            cache_dir,
            context=config.context,
            crop_size=config.crop_size,
            target_frames=config.target_frames,
            boxes=boxes,
        )
        chunk_results.append((clip, emb is not None))
    return chunk_results

