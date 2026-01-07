#!/usr/bin/env python3
"""
Visualize cached bounding boxes on the original video.

This script takes a cached boxes file (from train_lstm.py) and creates an annotated
video showing the tracked ball bounding boxes.

Usage:
    python training_scripts/visualize_cached_boxes.py \
        --boxes-cache shot_detection_cache/boxes/datasets_shot_vs_noshot_clips_no_shot_1112_cropped.npz \
        --output-video annotated_output.mp4 \
        --video-search-dir datasets/shot_vs_noshot_clips
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm


def find_video_from_cache_name(cache_path: Path, search_dirs: list[Path]) -> Optional[Path]:
    """
    Find the original video file corresponding to a cached boxes file.
    
    The cache filename is created by joining path parts with underscores.
    We try to match it by searching for video files with similar names.
    
    Cache name format: datasets_shot_vs_noshot_clips_no_shot_1112_cropped
    Video would be: datasets/shot_vs_noshot_clips/no_shot/1112_cropped.mp4
    """
    cache_name = cache_path.stem  # Remove .npz extension
    video_extensions = [".mp4", ".mov", ".avi", ".mkv"]
    
    # Parse the cache name to reconstruct the path
    # Format: datasets_shot_vs_noshot_clips_{shot_or_no_shot}_{number}_cropped
    parts = cache_name.split("_")
    
    # Try to find the pattern: ..._shot_... or ..._no_shot_...
    # Then extract the number after that
    shot_idx = None
    for i, part in enumerate(parts):
        if part == "shot" and i > 0 and parts[i-1] == "no":
            # This is "no_shot"
            shot_idx = i - 1
            break
        elif part == "shot" and (i == 0 or parts[i-1] != "no"):
            # This is just "shot"
            shot_idx = i
            break
    
    if shot_idx is not None:
        # Extract the number (should be after shot/no_shot)
        if shot_idx + 2 < len(parts):
            video_number = parts[shot_idx + 1]  # e.g., "1112"
            video_stem = f"{video_number}_cropped"  # e.g., "1112_cropped"
            
            # Determine if it's "shot" or "no_shot"
            if shot_idx > 0 and parts[shot_idx - 1] == "no":
                subdir = "no_shot"
            else:
                subdir = "shot"
            
            # Search for the exact video
            for search_dir in search_dirs:
                if not search_dir.exists():
                    continue
                video_dir = search_dir / subdir
                if video_dir.exists():
                    for ext in video_extensions:
                        video_path = video_dir / f"{video_stem}{ext}"
                        if video_path.exists():
                            return video_path
    
    # Fallback: try to match by the last parts (number_cropped)
    if len(parts) >= 2:
        # Try matching the last 2 parts (e.g., "1112_cropped")
        search_pattern = "_".join(parts[-2:])
        for search_dir in search_dirs:
            if not search_dir.exists():
                continue
            for ext in video_extensions:
                matches = list(search_dir.rglob(f"*{search_pattern}{ext}"))
                if matches:
                    # Prefer matches in no_shot or shot subdirectories
                    for match in matches:
                        if "no_shot" in str(match) or "shot" in str(match):
                            return match
                    return matches[0]
    
    return None


def load_boxes(cache_path: Path) -> np.ndarray:
    """Load boxes from cached npz file."""
    data = np.load(cache_path)
    
    # Debug: print available keys in the npz file
    logging.info(f"Available keys in npz file: {list(data.keys())}")
    
    if "boxes" not in data:
        raise KeyError(f"'boxes' key not found in {cache_path}. Available keys: {list(data.keys())}")
    
    boxes = data["boxes"]  # Shape: (num_frames, 5) where 5 = [x1, y1, x2, y2, conf]
    
    # Debug: print information about the boxes
    logging.info(f"Boxes array shape: {boxes.shape}")
    logging.info(f"Boxes dtype: {boxes.dtype}")
    
    # Check for NaN values
    nan_mask = np.isnan(boxes)
    nan_count = np.sum(nan_mask)
    total_elements = boxes.size
    logging.info(f"NaN elements: {nan_count}/{total_elements} ({100*nan_count/total_elements:.1f}%)")
    
    # Print statistics for non-NaN values
    valid_mask = ~nan_mask
    if np.any(valid_mask):
        valid_values = boxes[valid_mask]
        logging.info(f"Valid values range:")
        logging.info(f"  Min: {np.min(valid_values):.2f}")
        logging.info(f"  Max: {np.max(valid_values):.2f}")
        logging.info(f"  Mean: {np.mean(valid_values):.2f}")
        logging.info(f"  Std: {np.std(valid_values):.2f}")
    else:
        logging.warning("All values are NaN!")
    
    # Print first few frames (even if NaN)
    logging.info("First 10 frames:")
    for i in range(min(10, len(boxes))):
        box = boxes[i]
        if np.isnan(box).any():
            logging.info(f"  Frame {i}: NaN")
        else:
            logging.info(f"  Frame {i}: x1={box[0]:.1f}, y1={box[1]:.1f}, x2={box[2]:.1f}, y2={box[3]:.1f}, conf={box[4]:.3f}")
    
    # Print last few frames
    logging.info("Last 10 frames:")
    for i in range(max(0, len(boxes) - 10), len(boxes)):
        box = boxes[i]
        if np.isnan(box).any():
            logging.info(f"  Frame {i}: NaN")
        else:
            logging.info(f"  Frame {i}: x1={box[0]:.1f}, y1={box[1]:.1f}, x2={box[2]:.1f}, y2={box[3]:.1f}, conf={box[4]:.3f}")
    
    # Check if there are any valid boxes
    valid_boxes = []
    for i in range(len(boxes)):
        if not np.isnan(boxes[i]).any():
            valid_boxes.append(i)
    
    if valid_boxes:
        logging.info(f"Found valid boxes at frames: {valid_boxes[:20]}{'...' if len(valid_boxes) > 20 else ''}")
    else:
        logging.warning("No valid boxes found in the entire array!")
        # Check for other potential issues: all zeros, all negative, etc.
        if np.all(boxes == 0):
            logging.warning("All boxes are zeros (not NaN, but all zeros)")
        elif np.all(boxes < 0):
            logging.warning("All boxes have negative values")
        # Print a few raw values to see what's there
        logging.info("Sample raw box values (first 5 frames, all 5 elements):")
        for i in range(min(5, len(boxes))):
            logging.info(f"  Frame {i}: {boxes[i]}")
    
    return boxes


def draw_box(frame: np.ndarray, box: np.ndarray, color: tuple = (0, 255, 0), thickness: int = 2):
    """Draw a bounding box on the frame."""
    if np.isnan(box).any():
        return
    
    # Extract coordinates and confidence
    x1, y1, x2, y2 = box[:4].astype(int)
    conf = float(box[4]) if len(box) > 4 else 1.0
    
    # Clamp coordinates to frame bounds
    h, w = frame.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    
    # Ensure valid rectangle
    if x2 <= x1 or y2 <= y1:
        return
    
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw confidence text
    label = f"ball {conf:.2f}"
    (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    # Ensure text doesn't go out of bounds
    text_y = max(text_height + 4, y1)
    text_x = max(0, min(x1, w - text_width))
    cv2.rectangle(frame, (text_x, text_y - text_height - 4), (text_x + text_width, text_y), color, -1)
    cv2.putText(frame, label, (text_x, text_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def create_annotated_video(
    video_path: Path,
    boxes: np.ndarray,
    output_path: Path,
    show_progress: bool = True,
):
    """Create an annotated video with bounding boxes drawn."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Ensure boxes array matches video frames
    if len(boxes) < total_frames:
        logging.warning(
            f"Boxes array has {len(boxes)} frames but video has {total_frames}. "
            f"Padding boxes with NaN."
        )
        padded = np.full((total_frames, 5), np.nan, dtype=np.float32)
        padded[:len(boxes)] = boxes
        boxes = padded
    elif len(boxes) > total_frames:
        logging.warning(
            f"Boxes array has {len(boxes)} frames but video has {total_frames}. "
            f"Truncating boxes."
        )
        boxes = boxes[:total_frames]
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video writer for: {output_path}")
    
    frame_idx = 0
    boxes_drawn = 0
    boxes_missing = 0
    iterator = range(total_frames) if not show_progress else tqdm(range(total_frames), desc="Annotating frames")
    
    for _ in iterator:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx < len(boxes):
            box = boxes[frame_idx]
            if not np.isnan(box).any():
                # Green for detected boxes
                draw_box(frame, box, color=(0, 255, 0), thickness=2)
                boxes_drawn += 1
            else:
                # Draw a small indicator for missing detections
                cv2.circle(frame, (20, 20), 5, (0, 0, 255), -1)
                boxes_missing += 1
        
        writer.write(frame)
        frame_idx += 1
    
    logging.info(f"Drew {boxes_drawn} boxes, {boxes_missing} frames with no detection")
    
    cap.release()
    writer.release()
    logging.info(f"Saved annotated video to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize cached bounding boxes on the original video."
    )
    parser.add_argument(
        "--boxes-cache",
        type=Path,
        required=True,
        help="Path to the cached boxes .npz file.",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        required=True,
        help="Path to save the annotated output video.",
    )
    parser.add_argument(
        "--video-search-dir",
        type=Path,
        nargs="+",
        default=[Path("datasets/shot_vs_noshot_clips")],
        help="Directories to search for the original video file.",
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=None,
        help="Direct path to the video file (if known). Overrides search.",
    )
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    
    if not args.boxes_cache.exists():
        raise FileNotFoundError(f"Boxes cache file not found: {args.boxes_cache}")
    
    # Load boxes
    logging.info(f"Loading boxes from {args.boxes_cache}")
    logging.info(f"File size: {args.boxes_cache.stat().st_size} bytes")
    boxes = load_boxes(args.boxes_cache)
    logging.info(f"Loaded {len(boxes)} frame boxes")
    
    # Debug: check how many boxes are valid
    valid_boxes = sum(1 for i in range(len(boxes)) if not np.isnan(boxes[i]).any())
    logging.info(f"Valid boxes: {valid_boxes}/{len(boxes)} ({100*valid_boxes/len(boxes):.1f}%)")
    if valid_boxes > 0:
        # Show sample of first valid box
        for i in range(len(boxes)):
            if not np.isnan(boxes[i]).any():
                logging.info(f"Sample box at frame {i}: {boxes[i]}")
                break
    
    # Find video file
    if args.video_path:
        video_path = args.video_path
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
    else:
        logging.info("Searching for video file...")
        video_path = find_video_from_cache_name(args.boxes_cache, args.video_search_dir)
        if video_path is None:
            raise RuntimeError(
                f"Could not find video file for cache {args.boxes_cache}. "
                f"Please specify --video-path directly."
            )
        logging.info(f"Found video: {video_path}")
    
    # Create annotated video
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    create_annotated_video(video_path, boxes, args.output_video)
    logging.info("Done!")


if __name__ == "__main__":
    main()

