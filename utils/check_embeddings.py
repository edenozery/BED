#!/usr/bin/env python3
"""
Quick diagnostics for the shot detection cache.

1. Inspect the cached bounding boxes to report the width/height of
   the ball-centric boxes that are later cropped and embedded.
2. Inspect the cached embeddings to confirm their shape (per-frame length
   and embedding dimension) across clips.
"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from itertools import islice
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = REPO_ROOT / "shot_detection_cache"


def _iter_files(directory: Path, suffix: str, max_files: int | None) -> Iterable[Path]:
    if not directory.exists():
        return []
    files = sorted(directory.rglob(f"*{suffix}"))
    if max_files is None or max_files < 0:
        return files
    return list(islice(files, max_files))


def _summarize_boxes(box_paths: Sequence[Path]) -> Tuple[int, int, int, dict]:
    total_frames = 0
    valid_frames = 0
    widths: List[float] = []
    heights: List[float] = []
    clip_stats = {"min_valid": float("inf"), "max_valid": 0, "clips_seen": 0}

    for path in box_paths:
        with np.load(path) as data:
            boxes = data.get("boxes")
            if boxes is None:
                continue
            mask = ~np.isnan(boxes).all(axis=1)
            valid = boxes[mask]
            total_frames += boxes.shape[0]
            valid_frames += valid.shape[0]
            if valid.shape[0]:
                clip_widths = (valid[:, 2] - valid[:, 0]).tolist()
                clip_heights = (valid[:, 3] - valid[:, 1]).tolist()
                widths.extend(clip_widths)
                heights.extend(clip_heights)
            clip_stats["min_valid"] = min(clip_stats["min_valid"], int(valid.shape[0]))
            clip_stats["max_valid"] = max(clip_stats["max_valid"], int(valid.shape[0]))
            clip_stats["clips_seen"] += 1

    return widths, heights, total_frames, valid_frames, clip_stats


def _summarize_embeddings(embed_paths: Sequence[Path]) -> Tuple[List[int], List[int], List[int]]:
    frame_counts: List[int] = []
    dims: List[int] = []
    clip_lengths: List[int] = []
    for path in embed_paths:
        arr = np.load(path)
        if arr.ndim == 1:
            frame_counts.append(arr.shape[0])
            dims.append(1)
            clip_lengths.append(arr.shape[0])
        elif arr.ndim == 2:
            frame_counts.append(arr.shape[0])
            dims.append(arr.shape[1])
            clip_lengths.append(arr.shape[0])
        else:
            frame_counts.append(arr.shape[0])
            dims.append(arr.shape[-1])
            clip_lengths.append(arr.shape[0])
    return frame_counts, dims, clip_lengths


def _format_stats(values: List[float]) -> str:
    if not values:
        return "n/a"
    arr = np.array(values, dtype=float)
    return f"min={arr.min():.1f}, max={arr.max():.1f}, mean={arr.mean():.1f}, median={np.median(arr):.1f}"


def main(args: Namespace) -> None:
    box_dir = args.cache_dir / "boxes"
    embed_dir = args.cache_dir / "embeddings"

    box_paths = list(_iter_files(box_dir, ".npz", args.max_files))
    embed_paths = list(_iter_files(embed_dir, ".npy", args.max_files))

    print(f"Analyzing {len(box_paths)} box cache files and {len(embed_paths)} embedding files")
    if not box_paths:
        print(f"  No box cache files found under {box_dir}")
    else:
        widths, heights, total_frames, valid_frames, clip_stats = _summarize_boxes(box_paths)
        print("Bounding box stats (per frame, only valid detections):")
        print("  width:  ", _format_stats(widths))
        print("  height: ", _format_stats(heights))
        print(f"  Frames processed: {total_frames:,}, valid detections: {valid_frames:,}")
        print(
            f"  Clips seen: {clip_stats['clips_seen']} "
            f"(valid frames per clip range {clip_stats['min_valid']}–{clip_stats['max_valid']})"
        )

    if not embed_paths:
        print(f"  No embedding files found under {embed_dir}")
    else:
        frame_counts, dims, clip_lengths = _summarize_embeddings(embed_paths)
        print("Embedding stats:")
        print(f"  Frame counts per clip: {_format_stats(frame_counts)}")
        uniq_dims = sorted(set(d for d in dims if d > 0))
        print(f"  Embedding dimensions observed: {uniq_dims}")
        print(f"  Clips sampled: {len(clip_lengths)}")
        if clip_lengths:
            print(f"  Target length (per clip) ~ {_format_stats(clip_lengths)} frames")


if __name__ == "__main__":
    parser = ArgumentParser(description="Inspect shot detection cache boxes and embeddings.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Root of the shot_detection_cache directory.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=100,
        help="Max number of files to read per folder (-1 for all).",
    )
    parsed = parser.parse_args()
    main(parsed)

