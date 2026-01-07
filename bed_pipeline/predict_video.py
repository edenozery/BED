#!/usr/bin/env python3
"""
Predict on Video with Tiled Inference
======================================

This script runs object detection on a video using a trained YOLO model.
For high-resolution videos, it splits each frame into 640x640 tiles,
runs predictions on each tile, and combines results back to the full frame.

Usage:
    python predict_video.py \
        --model basketball_detector/train/weights/best.pt \
        --input video.mp4 \
        --output video_predictions.mp4

    # With custom tile size and overlap
    python predict_video.py \
        --model basketball_detector/train/weights/best.pt \
        --input video.mp4 \
        --output video_predictions.mp4 \
        --tile-size 640 \
        --overlap 100
"""

import argparse
import cv2
import numpy as np
import os
from pathlib import Path
import logging
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class names and colors
CLASS_NAMES = {
    0: 'ball',
    1: 'basket',
    2: 'person',
}

CLASS_COLORS = {
    0: (0, 255, 0),     # Green for ball
    1: (0, 165, 255),   # Orange for basket
    2: (255, 0, 255),   # Magenta for person
}

DEFAULT_COLOR = (255, 255, 255)


@dataclass
class Detection:
    """Single detection result."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    
    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)
    
    @property
    def area(self) -> int:
        return (self.x2 - self.x1) * (self.y2 - self.y1)


def calculate_iou(box1: Detection, box2: Detection) -> float:
    """Calculate Intersection over Union between two boxes."""
    x1 = max(box1.x1, box2.x1)
    y1 = max(box1.y1, box2.y1)
    x2 = min(box1.x2, box2.x2)
    y2 = min(box1.y2, box2.y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    union = box1.area + box2.area - intersection
    
    return intersection / union if union > 0 else 0.0


def non_max_suppression(detections: List[Detection], iou_threshold: float = 0.5) -> List[Detection]:
    """
    Apply Non-Maximum Suppression to remove duplicate detections.
    
    Args:
        detections: List of detections
        iou_threshold: IoU threshold for merging boxes
        
    Returns:
        Filtered list of detections
    """
    if not detections:
        return []
    
    # Sort by confidence (highest first)
    detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
    
    kept = []
    
    while detections:
        # Keep the highest confidence detection
        best = detections.pop(0)
        kept.append(best)
        
        # Remove detections with high IoU overlap (same class only)
        detections = [
            d for d in detections
            if d.class_id != best.class_id or calculate_iou(best, d) < iou_threshold
        ]
    
    return kept


def get_tiles(frame_width: int, frame_height: int, tile_size: int, overlap: int) -> List[Tuple[int, int, int, int]]:
    """
    Calculate tile positions for covering the entire frame.
    
    Args:
        frame_width: Width of the frame
        frame_height: Height of the frame
        tile_size: Size of each tile (square)
        overlap: Overlap between tiles
        
    Returns:
        List of (x1, y1, x2, y2) tuples for each tile
    """
    tiles = []
    step = tile_size - overlap
    
    # Handle case where tile_size >= frame dimension (single tile covers it)
    if step <= 0:
        step = tile_size  # No overlap if tile is too big
    
    y = 0
    while y < frame_height:
        x = 0
        while x < frame_width:
            x1 = x
            y1 = y
            x2 = min(x + tile_size, frame_width)
            y2 = min(y + tile_size, frame_height)
            
            tiles.append((x1, y1, x2, y2))
            
            # Move to next x position
            if x + tile_size >= frame_width:
                # We've covered the right edge, move to next row
                break
            
            x += step
            
            # Make sure we cover the right edge if we're close
            if x + tile_size > frame_width:
                x = max(0, frame_width - tile_size)
                if x == x1:
                    # Already at this position, don't repeat
                    break
        
        # Move to next y position
        if y + tile_size >= frame_height:
            # We've covered the bottom edge, done
            break
        
        y += step
        
        # Make sure we cover the bottom edge if we're close
        if y + tile_size > frame_height:
            y = max(0, frame_height - tile_size)
    
    return tiles


def predict_tile(
    model: YOLO,
    tile: np.ndarray,
    offset_x: int,
    offset_y: int,
    confidence_threshold: float = 0.25
) -> List[Detection]:
    """
    Run prediction on a single tile and return detections in full-frame coordinates.
    
    Args:
        model: YOLO model
        tile: Tile image (BGR)
        offset_x: X offset of tile in full frame
        offset_y: Y offset of tile in full frame
        confidence_threshold: Minimum confidence
        
    Returns:
        List of Detection objects with coordinates in full frame
    """
    detections = []
    
    # Resize tile to model input size if needed
    tile_h, tile_w = tile.shape[:2]
    
    # Run inference
    results = model(tile, conf=confidence_threshold, verbose=False)[0]
    
    if results.boxes is not None:
        boxes = results.boxes
        
        for i in range(len(boxes)):
            class_id = int(boxes.cls[i].item())
            confidence = float(boxes.conf[i].item())
            
            # Get box coordinates (in tile space)
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
            
            # Convert to full frame coordinates
            x1 = int(x1) + offset_x
            y1 = int(y1) + offset_y
            x2 = int(x2) + offset_x
            y2 = int(y2) + offset_y
            
            detections.append(Detection(
                x1=x1, y1=y1, x2=x2, y2=y2,
                confidence=confidence,
                class_id=class_id
            ))
    
    return detections


def predict_frame_tiled(
    model: YOLO,
    frame: np.ndarray,
    tile_size: int = 640,
    overlap: int = 100,
    confidence_threshold: float = 0.25,
    nms_threshold: float = 0.5
) -> List[Detection]:
    """
    Run tiled prediction on a full frame.
    
    Args:
        model: YOLO model
        frame: Full frame (BGR)
        tile_size: Size of each tile
        overlap: Overlap between tiles
        confidence_threshold: Minimum confidence
        nms_threshold: IoU threshold for NMS
        
    Returns:
        List of Detection objects for the full frame
    """
    frame_h, frame_w = frame.shape[:2]
    
    # If frame is smaller than tile size, just run on the whole frame
    if frame_w <= tile_size and frame_h <= tile_size:
        # Pad to tile_size if needed
        padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        padded[:frame_h, :frame_w] = frame
        detections = predict_tile(model, padded, 0, 0, confidence_threshold)
        # Clip detections to actual frame size
        detections = [
            Detection(
                x1=max(0, min(d.x1, frame_w)),
                y1=max(0, min(d.y1, frame_h)),
                x2=max(0, min(d.x2, frame_w)),
                y2=max(0, min(d.y2, frame_h)),
                confidence=d.confidence,
                class_id=d.class_id
            )
            for d in detections
            if d.x1 < frame_w and d.y1 < frame_h
        ]
        return non_max_suppression(detections, nms_threshold)
    
    # Get tile positions
    tiles = get_tiles(frame_w, frame_h, tile_size, overlap)
    
    all_detections = []
    
    for x1, y1, x2, y2 in tiles:
        # Extract tile
        tile = frame[y1:y2, x1:x2]
        
        # Pad tile if it's smaller than tile_size
        tile_h, tile_w = tile.shape[:2]
        if tile_w < tile_size or tile_h < tile_size:
            padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            padded[:tile_h, :tile_w] = tile
            tile = padded
        
        # Run prediction
        detections = predict_tile(model, tile, x1, y1, confidence_threshold)
        all_detections.extend(detections)
    
    # Apply NMS to remove duplicates from overlapping tiles
    return non_max_suppression(all_detections, nms_threshold)


def draw_tile_grid(
    frame: np.ndarray,
    tiles: List[Tuple[int, int, int, int]],
    color: Tuple[int, int, int] = (128, 128, 128),
    thickness: int = 1
) -> np.ndarray:
    """
    Draw tile grid lines on the frame to visualize how the frame is split.
    
    Args:
        frame: Input frame (BGR)
        tiles: List of (x1, y1, x2, y2) tuples for each tile
        color: Line color (BGR)
        thickness: Line thickness
        
    Returns:
        Frame with grid lines drawn
    """
    annotated = frame.copy()
    
    for x1, y1, x2, y2 in tiles:
        # Draw rectangle for each tile
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
    
    return annotated


def save_detection_crop(
    frame: np.ndarray,
    detection: Detection,
    output_dir: Path,
    frame_idx: int,
    detection_idx: int,
    class_names: Dict[int, str] = None,
    padding: int = 10
) -> str:
    """
    Save a cropped image of a detected object.
    
    Args:
        frame: Original frame (BGR)
        detection: Detection object
        output_dir: Directory to save crops
        frame_idx: Frame number
        detection_idx: Detection index within frame
        class_names: Dict mapping class_id to name
        padding: Padding around detection (pixels)
        
    Returns:
        Path to saved image
    """
    if class_names is None:
        class_names = CLASS_NAMES
    
    class_name = class_names.get(detection.class_id, f"class_{detection.class_id}")
    
    # Create class-specific subdirectory
    class_dir = output_dir / class_name
    class_dir.mkdir(parents=True, exist_ok=True)
    
    # Get crop coordinates with padding
    h, w = frame.shape[:2]
    x1 = max(0, detection.x1 - padding)
    y1 = max(0, detection.y1 - padding)
    x2 = min(w, detection.x2 + padding)
    y2 = min(h, detection.y2 + padding)
    
    # Crop the detection
    crop = frame[y1:y2, x1:x2]
    
    # Skip if crop is too small
    if crop.shape[0] < 5 or crop.shape[1] < 5:
        return None
    
    # Save with descriptive filename
    filename = f"frame{frame_idx:06d}_det{detection_idx:02d}_{class_name}_conf{detection.confidence:.2f}.jpg"
    filepath = class_dir / filename
    
    cv2.imwrite(str(filepath), crop)
    
    return str(filepath)


def draw_detections(
    frame: np.ndarray,
    detections: List[Detection],
    class_names: Dict[int, str] = None,
    class_colors: Dict[int, Tuple[int, int, int]] = None
) -> np.ndarray:
    """
    Draw detection boxes on frame.
    
    Args:
        frame: Input frame (BGR)
        detections: List of detections
        class_names: Dict mapping class_id to name
        class_colors: Dict mapping class_id to BGR color
        
    Returns:
        Annotated frame
    """
    if class_names is None:
        class_names = CLASS_NAMES
    if class_colors is None:
        class_colors = CLASS_COLORS
    
    annotated = frame.copy()
    
    for det in detections:
        color = class_colors.get(det.class_id, DEFAULT_COLOR)
        class_name = class_names.get(det.class_id, f"class_{det.class_id}")
        
        # Draw rectangle
        cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        
        # Draw center point
        cx, cy = det.center
        cv2.circle(annotated, (cx, cy), 5, color, -1)
        
        # Draw label
        label = f"{class_name}: {det.confidence:.2f}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        
        # Label background
        cv2.rectangle(
            annotated,
            (det.x1, det.y1 - label_h - 10),
            (det.x1 + label_w + 4, det.y1),
            color, -1
        )
        
        # Label text
        cv2.putText(
            annotated, label,
            (det.x1 + 2, det.y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
    
    return annotated


def format_time(seconds: float) -> str:
    """Format seconds into human readable time string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


def convert_to_mp4(input_path: str, output_path: str) -> bool:
    """
    Convert video to MP4 using ffmpeg for better compatibility.
    
    Args:
        input_path: Path to input video (e.g., .avi)
        output_path: Path to output video (.mp4)
        
    Returns:
        True if successful, False otherwise
    """
    import subprocess
    
    try:
        # Use ffmpeg to convert with H.264 codec
        cmd = [
            'ffmpeg',
            '-y',  # Overwrite output file
            '-i', input_path,
            '-c:v', 'libx264',  # H.264 codec
            '-preset', 'fast',  # Encoding speed/quality tradeoff
            '-crf', '23',  # Quality (lower = better, 18-28 typical)
            '-pix_fmt', 'yuv420p',  # Pixel format for compatibility
            '-movflags', '+faststart',  # Web-friendly
            '-loglevel', 'warning',  # Show warnings and errors
            output_path
        ]
        
        logger.info(f"Running ffmpeg conversion...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        
        if result.returncode == 0 and os.path.exists(output_path):
            # Verify output file has content
            if os.path.getsize(output_path) > 1000:
                # Remove temp file
                if os.path.exists(input_path):
                    os.remove(input_path)
                logger.info(f"✓ Converted to MP4: {output_path}")
                return True
            else:
                logger.error(f"Output file too small, conversion may have failed")
                return False
        else:
            logger.error(f"ffmpeg failed with code {result.returncode}")
            if result.stderr:
                logger.error(f"ffmpeg stderr: {result.stderr}")
            if result.stdout:
                logger.error(f"ffmpeg stdout: {result.stdout}")
            return False
            
    except subprocess.TimeoutExpired:
        logger.error("ffmpeg conversion timed out")
        return False
    except FileNotFoundError:
        logger.warning("ffmpeg not found. Keeping original AVI file.")
        return False
    except Exception as e:
        logger.error(f"Conversion error: {e}")
        return False


def create_video_writer(output_path: str, fps: float, width: int, height: int):
    """
    Create a video writer using avc1 codec for MP4 output.
    Simple and reliable approach matching draw_rectangle_video.py.
    """
    frame_size = (width, height)
    fourcc = cv2.VideoWriter_fourcc(*'avc1')  # Safe MP4 codec
    
    writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
    
    if writer.isOpened():
        logger.info(f"Video writer opened: {output_path}")
        logger.info(f"  Frame size: {width}x{height}, FPS: {fps}")
        return writer, output_path, frame_size
    else:
        logger.error(f"Failed to open video writer for: {output_path}")
        return None, output_path, frame_size




def process_video(
    model_path: str,
    input_video: str,
    output_video: str,
    tile_size: int = 640,
    overlap: int = 100,
    confidence_threshold: float = 0.25,
    nms_threshold: float = 0.5,
    show_preview: bool = False,
    device: str = "cuda",
    chunk_duration: int = 60,  # Duration of each chunk in seconds
    draw_tiles: bool = False,  # Draw tile grid lines
    crops_dir: str = None,  # Directory to save detection crops
    detections_log: str = None  # Path to txt file for logging detections
):
    """
    Process video with tiled object detection, saving in chunks.
    
    Args:
        model_path: Path to YOLO model weights
        input_video: Path to input video
        output_video: Path to output video
        tile_size: Size of each tile
        overlap: Overlap between tiles
        confidence_threshold: Minimum detection confidence
        nms_threshold: IoU threshold for NMS
        show_preview: Show preview window
        device: Device to run on ('cuda' or 'cpu')
        chunk_duration: Duration of each chunk in seconds (default: 60)
        draw_tiles: Draw tile grid lines on the output video
        crops_dir: Directory to save cropped images of detections (None to disable)
        detections_log: Path to txt file for logging all detections per frame (None to disable)
    """
    import time
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    model.to(device)
    
    # Get class names from model if available
    class_names = CLASS_NAMES.copy()
    if hasattr(model, 'names') and model.names:
        class_names = model.names
    
    # Get model's expected input resolution
    model_imgsz = None
    if hasattr(model, 'overrides') and 'imgsz' in model.overrides:
        model_imgsz = model.overrides['imgsz']
    elif hasattr(model, 'args') and hasattr(model.args, 'imgsz'):
        model_imgsz = model.args.imgsz
    
    logger.info(f"Model classes: {class_names}")
    logger.info(f"Model expected input resolution: {model_imgsz if model_imgsz else 'default (640)'}")
    
    # Open video
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        logger.error(f"Could not open video: {input_video}")
        return
    
    # Get video properties (keep fps as float, matching draw_rectangle_video.py)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate chunk info
    frames_per_chunk = int(fps * chunk_duration)
    total_chunks = (total_frames + frames_per_chunk - 1) // frames_per_chunk
    total_duration = total_frames / fps
    
    logger.info(f"Video: {frame_width}x{frame_height} @ {fps:.2f}fps, {total_frames} frames")
    logger.info(f"Duration: {format_time(total_duration)}")
    logger.info(f"Tile size: {tile_size}, Overlap: {overlap}")
    logger.info(f"Chunk duration: {chunk_duration}s ({frames_per_chunk} frames)")
    logger.info(f"Total chunks: {total_chunks}")
    
    # Calculate number of tiles per frame
    tiles = get_tiles(frame_width, frame_height, tile_size, overlap)
    logger.info(f"Tiles per frame: {len(tiles)}")
    
    # Prepare output paths
    output_path = Path(output_video)
    output_dir = output_path.parent
    output_stem = output_path.stem
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create crops directory if specified
    crops_path = None
    if crops_dir:
        crops_path = Path(crops_dir)
        crops_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving detection crops to: {crops_path}")
    
    # Open detections log file if specified
    detections_log_file = None
    if detections_log:
        detections_log_path = Path(detections_log)
        detections_log_path.parent.mkdir(parents=True, exist_ok=True)
        detections_log_file = open(detections_log_path, 'w')
        logger.info(f"Logging detections to: {detections_log_path}")
    
    if draw_tiles:
        logger.info("Drawing tile grid on output video")
    
    frame_count = 0
    total_detections = 0
    current_chunk = 0
    chunk_frame_count = 0
    chunk_detections = 0
    chunk_start_time = time.time()
    overall_start_time = time.time()
    
    # Create first chunk writer
    chunk_output_path = str(output_dir / f"{output_stem}_chunk{current_chunk + 1:03d}.mp4")
    out, chunk_final_path, expected_frame_size = create_video_writer(
        chunk_output_path, fps, frame_width, frame_height
    )
    if out is None:
        logger.error("Failed to create video writer")
        cap.release()
        return
    
    logger.info(f"Writer opened: {out.isOpened()}")
    saved_chunks = []  # Track saved chunks
    frames_written = 0  # Track frames written to current chunk
    
    logger.info("=" * 60)
    logger.info(f"Processing chunk 1/{total_chunks}...")
    logger.info("=" * 60)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run tiled prediction
        detections = predict_frame_tiled(
            model, frame, tile_size, overlap,
            confidence_threshold, nms_threshold
        )
        
        total_detections += len(detections)
        chunk_detections += len(detections)
        
        # Draw tile grid if enabled
        annotated = frame.copy()
        if draw_tiles:
            annotated = draw_tile_grid(annotated, tiles, color=(100, 100, 100), thickness=1)
        
        # Draw detections
        annotated = draw_detections(annotated, detections, class_names)
        
        # Save detection crops if enabled
        if crops_path and detections:
            for det_idx, det in enumerate(detections):
                save_detection_crop(
                    frame, det, crops_path, frame_count, det_idx, class_names
                )
        
        # Log detections to txt file if enabled (all detections >= 0.2 confidence)
        if detections_log_file:
            # Filter detections with confidence >= 0.2
            log_detections = [d for d in detections if d.confidence >= 0.2]
            if log_detections:
                # Format: class_name,x1,y1,x2,y2,confidence
                det_strings = []
                for det in log_detections:
                    class_name = class_names.get(det.class_id, f"class_{det.class_id}")
                    det_str = f"{class_name},{det.x1},{det.y1},{det.x2},{det.y2},{det.confidence:.3f}"
                    det_strings.append(det_str)
                line = ";".join(det_strings)
            else:
                line = ""  # Empty line for frames with no detections
            detections_log_file.write(f"{frame_count}:{line}\n")
        
        # Add frame info
        current_time_in_video = frame_count / fps
        info_text = f"Time: {format_time(current_time_in_video)} | Detections: {len(detections)}"
        cv2.putText(annotated, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Validate frame size before writing
        h, w = annotated.shape[:2]
        if (w, h) != expected_frame_size:
            logger.error(f"Frame size mismatch! Expected {expected_frame_size}, got ({w}, {h})")
            # Resize to expected size
            annotated = cv2.resize(annotated, expected_frame_size)
        
        # Ensure frame is BGR (3 channels)
        if len(annotated.shape) != 3 or annotated.shape[2] != 3:
            logger.error(f"Invalid frame format: {annotated.shape}")
            continue
        
        # Write frame
        out.write(annotated)
        frames_written += 1
        
        # Show preview
        if show_preview:
            # Resize for preview if too large
            preview = annotated
            if frame_width > 1280:
                scale = 1280 / frame_width
                preview = cv2.resize(annotated, None, fx=scale, fy=scale)
            
            cv2.imshow("Preview", preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logger.info("Preview closed by user")
                break
        
        frame_count += 1
        chunk_frame_count += 1
        
        # Progress update every 30 frames
        if frame_count % 30 == 0:
            elapsed = time.time() - chunk_start_time
            frames_remaining_in_chunk = frames_per_chunk - chunk_frame_count
            if chunk_frame_count > 0:
                time_per_frame = elapsed / chunk_frame_count
                eta_chunk = time_per_frame * frames_remaining_in_chunk
                
                # Overall progress
                overall_progress = frame_count / total_frames * 100
                frames_remaining_total = total_frames - frame_count
                eta_total = time_per_frame * frames_remaining_total
                
                logger.info(
                    f"Chunk {current_chunk + 1}/{total_chunks}: "
                    f"{chunk_frame_count}/{frames_per_chunk} frames "
                    f"({chunk_frame_count/frames_per_chunk*100:.0f}%) | "
                    f"ETA chunk: {format_time(eta_chunk)} | "
                    f"ETA total: {format_time(eta_total)} | "
                    f"Overall: {overall_progress:.1f}%"
                )
        
        # Check if chunk is complete
        if chunk_frame_count >= frames_per_chunk:
            # Close current chunk
            out.release()
            
            chunk_elapsed = time.time() - chunk_start_time
            
            # File already saved as MP4
            saved_chunks.append(Path(chunk_final_path))
            
            # Check file size
            file_size = os.path.getsize(chunk_final_path) if os.path.exists(chunk_final_path) else 0
            file_size_mb = file_size / (1024 * 1024)
            
            logger.info("")
            logger.info("=" * 60)
            logger.info(f"✓ Chunk {current_chunk + 1}/{total_chunks} SAVED")
            logger.info(f"  File: {chunk_final_path}")
            logger.info(f"  Size: {file_size_mb:.1f} MB")
            logger.info(f"  Frames written: {frames_written}")
            logger.info(f"  Detections: {chunk_detections}")
            logger.info(f"  Time: {format_time(chunk_elapsed)}")
            if file_size < 1000:
                logger.warning(f"  ⚠️ File is very small ({file_size} bytes) - may be corrupted!")
            logger.info("=" * 60)
            
            # Start next chunk
            current_chunk += 1
            chunk_frame_count = 0
            chunk_detections = 0
            frames_written = 0
            chunk_start_time = time.time()
            
            if frame_count < total_frames:
                chunk_output_path = str(output_dir / f"{output_stem}_chunk{current_chunk + 1:03d}.mp4")
                out, chunk_final_path, expected_frame_size = create_video_writer(
                    chunk_output_path, fps, frame_width, frame_height
                )
                if out is None:
                    logger.error("Failed to create video writer for next chunk")
                    break
                logger.info(f"Writer opened: {out.isOpened()}")
                logger.info(f"Processing chunk {current_chunk + 1}/{total_chunks}...")
                logger.info("")
    
    # Close final chunk if it has frames
    if chunk_frame_count > 0:
        out.release()
        chunk_elapsed = time.time() - chunk_start_time
        
        # File already saved as MP4
        saved_chunks.append(Path(chunk_final_path))
        
        # Check file size
        file_size = os.path.getsize(chunk_final_path) if os.path.exists(chunk_final_path) else 0
        file_size_mb = file_size / (1024 * 1024)
        
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"✓ Chunk {current_chunk + 1}/{total_chunks} SAVED (final)")
        logger.info(f"  File: {chunk_final_path}")
        logger.info(f"  Size: {file_size_mb:.1f} MB")
        logger.info(f"  Frames written: {frames_written}")
        logger.info(f"  Detections: {chunk_detections}")
        logger.info(f"  Time: {format_time(chunk_elapsed)}")
        if file_size < 1000:
            logger.warning(f"  ⚠️ File is very small ({file_size} bytes) - may be corrupted!")
        logger.info("=" * 60)
    else:
        out.release()
    
    # Cleanup
    cap.release()
    if show_preview:
        cv2.destroyAllWindows()
    
    # Close detections log file
    if detections_log_file:
        detections_log_file.close()
        logger.info(f"Detections log saved to: {detections_log}")
    
    # Overall summary
    total_elapsed = time.time() - overall_start_time
    logger.info("")
    logger.info("=" * 60)
    logger.info("COMPLETE - Overall Summary")
    logger.info("=" * 60)
    logger.info(f"Total frames processed: {frame_count}")
    logger.info(f"Total detections: {total_detections}")
    logger.info(f"Avg detections/frame: {total_detections / max(frame_count, 1):.1f}")
    logger.info(f"Total processing time: {format_time(total_elapsed)}")
    logger.info(f"Processing speed: {frame_count / total_elapsed:.1f} fps")
    logger.info(f"Chunks saved: {current_chunk + 1}")
    logger.info(f"Output directory: {output_dir}")
    if detections_log:
        logger.info(f"Detections log: {detections_log}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Run object detection on video with tiled inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python predict_video.py \\
        --model basketball_detector/train/weights/best.pt \\
        --input nba_clip.mp4 \\
        --output nba_clip_predictions.mp4

    # With custom settings
    python predict_video.py \\
        --model basketball_detector/train/weights/best.pt \\
        --input nba_clip.mp4 \\
        --output nba_clip_predictions.mp4 \\
        --tile-size 640 \\
        --overlap 100 \\
        --confidence 0.3

    # With preview window
    python predict_video.py \\
        --model basketball_detector/train/weights/best.pt \\
        --input nba_clip.mp4 \\
        --output nba_clip_predictions.mp4 \\
        --preview
        """
    )
    
    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help='Path to YOLO model weights (.pt file)'
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Path to input video'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='Path to output video'
    )
    
    parser.add_argument(
        '--tile-size',
        type=int,
        default=640,
        help='Size of each tile (default: 640)'
    )
    
    parser.add_argument(
        '--overlap',
        type=int,
        default=100,
        help='Overlap between tiles in pixels (default: 100)'
    )
    
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.25,
        help='Minimum detection confidence (default: 0.25)'
    )
    
    parser.add_argument(
        '--nms-threshold',
        type=float,
        default=0.5,
        help='IoU threshold for NMS (default: 0.5)'
    )
    
    parser.add_argument(
        '--preview',
        action='store_true',
        help='Show preview window during processing'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to run on: cuda or cpu (default: cuda)'
    )
    
    parser.add_argument(
        '--chunk-duration',
        type=int,
        default=60,
        help='Duration of each output chunk in seconds (default: 60)'
    )
    
    parser.add_argument(
        '--draw-tiles',
        action='store_true',
        help='Draw tile grid lines on the output video to visualize frame splitting'
    )
    
    parser.add_argument(
        '--crops-dir',
        type=str,
        default=None,
        help='Directory to save cropped images of detected objects (disabled if not specified)'
    )
    
    parser.add_argument(
        '--detections-log',
        type=str,
        default=None,
        help='Path to txt file for logging all detections per frame (format: frame_num:det1;det2;...)'
    )
    
    args = parser.parse_args()
    
    # Validate paths
    if not Path(args.model).exists():
        logger.error(f"Model not found: {args.model}")
        return 1
    
    if not Path(args.input).exists():
        logger.error(f"Input video not found: {args.input}")
        return 1
    
    # Create output directory if needed
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("Video Prediction with Tiled Inference")
    logger.info("=" * 60)
    logger.info(f"Model:         {args.model}")
    logger.info(f"Input:         {args.input}")
    logger.info(f"Output:        {args.output}")
    logger.info(f"Tile size:     {args.tile_size}")
    logger.info(f"Overlap:       {args.overlap}")
    logger.info(f"Confidence:    {args.confidence}")
    logger.info(f"Device:        {args.device}")
    logger.info(f"Chunk duration: {args.chunk_duration}s")
    logger.info(f"Draw tiles:    {args.draw_tiles}")
    logger.info(f"Crops dir:     {args.crops_dir if args.crops_dir else 'disabled'}")
    logger.info(f"Detections log: {args.detections_log if args.detections_log else 'disabled'}")
    logger.info("=" * 60)
    
    try:
        process_video(
            args.model,
            args.input,
            args.output,
            args.tile_size,
            args.overlap,
            args.confidence,
            args.nms_threshold,
            args.preview,
            args.device,
            args.chunk_duration,
            args.draw_tiles,
            args.crops_dir,
            args.detections_log
        )
        logger.info("✓ Video processing complete!")
        return 0
    except Exception as e:
        logger.error(f"Error processing video: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    exit(main())

