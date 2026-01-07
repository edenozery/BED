#!/usr/bin/env python3
"""
Preprocess clips by running detection + tracking + embedding extraction and caching the results.
"""

import argparse
import logging
import multiprocessing
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))

from training_scripts.clip_processing import (
    PreprocessConfig,
    chunked_iterable,
    clip_has_cached_embeddings,
    list_video_clips,
    process_clip_chunk,
    sanitize_cache_path,
)
from bed_pipeline.pipeline import crop_ball


def gather_clips(directories):
    clips = []
    for directory in directories:
        directory = Path(directory)
        if not directory.exists():
            logging.warning("Skipping missing directory: %s", directory)
            continue
        clips.extend(list_video_clips(directory))
    return clips

def _boxes_cache_path(cache_dir: Path, clip_path: Path) -> Path:
    root = cache_dir / "boxes"
    return sanitize_cache_path(root, clip_path).with_suffix(".npz")


def _save_ball_crop_demo(
    clip_path: Path,
    cache_dir: Path,
    context: float,
    crop_size: int,
    output_root: Path,
) -> None:
    cache_path = _boxes_cache_path(cache_dir, clip_path)
    if not cache_path.exists():
        logging.warning("Box cache missing for %s, skipping demo crop", clip_path)
        return

    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / f"{clip_path.stem}_ball_crops.mp4"

    with np.load(cache_path) as data:
        boxes = data.get("boxes")
    if boxes is None or not boxes.size:
        logging.warning("No boxes stored for %s; skipping demo crop", clip_path)
        return

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logging.warning("Cannot open demo clip %s for cropping", clip_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (crop_size, crop_size))

    idx = 0
    total = int(boxes.shape[0])
    last_box: Optional[Tuple[int, int, int, int, float]] = None
    while idx < total:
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
        writer.write(crop)
        idx += 1

    cap.release()
    writer.release()
    logging.info("Saved ball-centric crop demo for %s -> %s", clip_path.name, out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Cache boxes and embeddings for shot detection clips."
    )
    parser.add_argument(
        "--clips-dir",
        type=Path,
        nargs="+",
        required=True,
        help="Directories containing video clips to preprocess.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "shot_detection_cache",
        help="Directory where boxes and embeddings caches are stored.",
    )
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "basketball_detector/train3/weights/best.pt",
        help="YOLO weights used for detection.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device used for detection/embedding.")
    parser.add_argument("--context", type=float, default=1.4, help="Crop context multiplier.")
    parser.add_argument("--crop-size", type=int, default=112, help="Crop size for ResNet input.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--tracking-mode", type=str, default="window", choices=["none", "kalman", "neural", "window"])
    parser.add_argument("--tracking-window", type=float, default=3.0, help="Tracking window size in seconds.")
    parser.add_argument("--tracking-interp-gap", type=float, default=0.1, help="Interpolation gap (in seconds).")
    parser.add_argument("--tracking-similarity-threshold", type=float, default=0.65, help="Cosine similarity threshold.")
    parser.add_argument("--target-frames", type=int, default=150, help="Number of frames to sample per clip.")
    parser.add_argument("--chunk-size", type=int, default=1, help="Number of clips per worker chunk.")
    parser.add_argument("--num-workers", type=int, default=16, help="Parallel worker processes.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension for resnet placeholder.")
    parser.add_argument("--num-layers", type=int, default=1, help="Number of LSTM layers (for resnet class).")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout for the ResNet-LSTM wrapper.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cache_dir = args.cache_dir
    clip_paths = gather_clips(args.clips_dir)
    if not clip_paths:
        logging.error("No clips found in %s", args.clips_dir)
        return

    to_process = [clip for clip in clip_paths if not clip_has_cached_embeddings(clip, cache_dir)]
    skipped = len(clip_paths) - len(to_process)
    logging.info(
        "Preparing %d/%d clips (skipping %d already cached clip(s))",
        len(to_process),
        len(clip_paths),
        skipped,
    )

    config = PreprocessConfig(
        yolo_weights=args.yolo_weights,
        device=args.device,
        context=args.context,
        crop_size=args.crop_size,
        confidence=args.confidence,
        tracking_mode=args.tracking_mode,
        tracking_window=args.tracking_window,
        tracking_interp_gap=args.tracking_interp_gap,
        tracking_similarity_threshold=args.tracking_similarity_threshold,
        target_frames=args.target_frames,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )

    demo_clips = clip_paths[:2]
    demo_targets = [clip for clip in demo_clips if clip in to_process]
    success = 0
    failures = 0

    if demo_targets:
        logging.info("Preprocessing demo clip(s) first: %s", ", ".join(c.name for c in demo_targets))
        demo_results = process_clip_chunk(demo_targets, cache_dir, config, 0, 1)
        for clip, ok in demo_results:
            success += int(ok)
            failures += int(not ok)
            if clip in to_process:
                to_process.remove(clip)
    demo_output = cache_dir / "ball_crop_examples"
    for clip in demo_clips:
        _save_ball_crop_demo(clip, cache_dir, context=args.context, crop_size=args.crop_size, output_root=demo_output)

    if not to_process:
        logging.info("All clips already preprocessed.")
        return

    chunked = list(chunked_iterable(to_process, max(1, args.chunk_size)))
    total_chunks = len(chunked)
    if total_chunks == 0:
        logging.info("No chunks to process.")
        return

    num_workers = max(1, args.num_workers)
    if sys.platform == "darwin" and num_workers > 1:
        try:
            multiprocessing.set_start_method("spawn", force=True)
        except RuntimeError:
            pass

    logging.info("Running preprocessing with %d worker(s), %d chunk(s)", num_workers, total_chunks)

    task_args = [
        (chunk, cache_dir, config, idx + 1, total_chunks) for idx, chunk in enumerate(chunked)
    ]

    with multiprocessing.Pool(processes=num_workers) as pool:
        for chunk_results in pool.starmap(process_clip_chunk, task_args):
            for clip, ok in chunk_results:
                if ok:
                    success += 1
                else:
                    failures += 1
                    logging.warning("Clip %s failed to preprocess", clip)

    logging.info(
        "Preprocessing complete: %d succeeded, %d failed, %d skipped (cached).",
        success,
        failures,
        skipped,
    )

    demo_clips = clip_paths[:2]
    if demo_clips:
        demo_output = cache_dir / "ball_crop_examples"
        for clip in demo_clips:
            _save_ball_crop_demo(
                clip,
                cache_dir,
                context=args.context,
                crop_size=args.crop_size,
                output_root=demo_output,
            )


if __name__ == "__main__":
    main()

