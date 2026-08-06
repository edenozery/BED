#!/usr/bin/env python3
"""
Extract white-ish pixels (court boundaries) from video frames.

For each frame:
1) Filter for white-ish pixels using color thresholds
2) Detect lines using LSD (Line Segment Detector)
3) Output video showing white pixels and detected lines
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", type=Path, required=True, help="Input video")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output video with white-ish pixels")
    p.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    p.add_argument("--white-threshold", type=int, default=200, help="Minimum RGB value for white detection (0-255)")
    p.add_argument("--min-brightness", type=int, default=180, help="Minimum brightness for white detection (0-255)")
    p.add_argument("--saturation-max", type=int, default=50, help="Maximum saturation for white detection (0-255)")
    p.add_argument("--lsd-scale", type=float, default=0.8, help="LSD scale factor")
    p.add_argument("--lsd-sigma", type=float, default=0.6, help="LSD Gaussian blur sigma")
    p.add_argument("--lsd-quant", type=float, default=2.0, help="LSD bound to quantization error")
    p.add_argument("--lsd-ang-th", type=float, default=22.5, help="LSD angle tolerance in degrees")
    p.add_argument("--lsd-log-eps", type=float, default=0.0, help="LSD detection threshold (negative for default)")
    p.add_argument("--lsd-density-th", type=float, default=0.7, help="LSD minimal density of region points")
    p.add_argument("--lsd-n-bins", type=int, default=1024, help="LSD number of pseudo-ordering bins")
    p.add_argument("--show-lines-only", action="store_true", help="Show only detected lines (no white pixels)")
    p.add_argument("--gap-fill-dilate", type=int, default=0, help="Dilate white mask to fill gaps (kernel size, 0=disabled)")
    p.add_argument("--gap-fill-close", type=int, default=0, help="Morphological closing to fill gaps (kernel size, 0=disabled)")
    p.add_argument("--merge-lines-dist", type=float, default=0.0, help="Merge line segments within this distance (0=disabled)")
    p.add_argument("--merge-lines-angle-deg", type=float, default=5.0, help="Max angle difference for merging lines (degrees)")
    return p.parse_args()


def filter_white_pixels(frame: np.ndarray, white_threshold: int, min_brightness: int, saturation_max: int) -> np.ndarray:
    """
    Filter white-ish pixels from the frame.
    
    Args:
        frame: BGR image
        white_threshold: Minimum RGB value (all channels should be >= this)
        min_brightness: Minimum brightness (V in HSV)
        saturation_max: Maximum saturation (S in HSV) - white has low saturation
    
    Returns:
        Binary mask (uint8) where white pixels are 255
    """
    # Convert to HSV for better white detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # White pixels have:
    # - Low saturation (S channel is low)
    # - High brightness/value (V channel is high)
    # - In RGB: all channels are high
    
    # HSV-based mask
    _, s, v = cv2.split(hsv)
    hsv_mask = (s <= saturation_max) & (v >= min_brightness)
    
    # RGB-based mask (all channels should be high)
    b, g, r = cv2.split(frame)
    rgb_mask = (r >= white_threshold) & (g >= white_threshold) & (b >= white_threshold)
    
    # Combine both conditions
    white_mask = hsv_mask & rgb_mask
    
    return (white_mask * 255).astype(np.uint8)


def fill_gaps(white_mask: np.ndarray, dilate_size: int, close_size: int) -> np.ndarray:
    """
    Fill gaps in the white mask using morphological operations.
    
    Args:
        white_mask: Binary mask (uint8)
        dilate_size: Dilation kernel size (0=disabled)
        close_size: Closing kernel size (0=disabled)
    
    Returns:
        Processed mask with gaps filled
    """
    result = white_mask.copy()
    
    if dilate_size > 0:
        kernel = np.ones((dilate_size, dilate_size), np.uint8)
        result = cv2.dilate(result, kernel, iterations=1)
    
    if close_size > 0:
        kernel = np.ones((close_size, close_size), np.uint8)
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    
    return result


def merge_line_segments(lines: np.ndarray, max_dist: float, max_angle_deg: float) -> np.ndarray:
    """
    Merge close and collinear line segments.
    
    Args:
        lines: Array of line segments from LSD (Nx1x4 format)
        max_dist: Maximum distance between endpoints to merge
        max_angle_deg: Maximum angle difference in degrees to merge
    
    Returns:
        Merged line segments
    """
    if lines is None or len(lines) == 0:
        return lines
    
    import math
    
    max_angle_rad = math.radians(max_angle_deg)
    merged = []
    used = [False] * len(lines)
    
    for i in range(len(lines)):
        if used[i]:
            continue
        
        line1 = lines[i][0]
        x1a, y1a, x1b, y1b = line1
        
        # Calculate angle of line1
        dx1 = x1b - x1a
        dy1 = y1b - y1a
        len1 = math.sqrt(dx1*dx1 + dy1*dy1)
        if len1 < 1e-6:
            continue
        angle1 = math.atan2(dy1, dx1)
        
        # Try to merge with other lines
        merged_line = line1.copy()
        merged_with_any = False
        
        for j in range(i + 1, len(lines)):
            if used[j]:
                continue
            
            line2 = lines[j][0]
            x2a, y2a, x2b, y2b = line2
            
            # Calculate angle of line2
            dx2 = x2b - x2a
            dy2 = y2b - y2a
            len2 = math.sqrt(dx2*dx2 + dy2*dy2)
            if len2 < 1e-6:
                continue
            angle2 = math.atan2(dy2, dx2)
            
            # Check angle difference
            angle_diff = abs(angle1 - angle2)
            angle_diff = min(angle_diff, math.pi - angle_diff)  # Handle wrap-around
            
            if angle_diff > max_angle_rad:
                continue
            
            # Check if endpoints are close
            dists = [
                math.sqrt((x1a - x2a)**2 + (y1a - y2a)**2),
                math.sqrt((x1a - x2b)**2 + (y1a - y2b)**2),
                math.sqrt((x1b - x2a)**2 + (y1b - y2a)**2),
                math.sqrt((x1b - x2b)**2 + (y1b - y2b)**2),
            ]
            min_dist = min(dists)
            
            if min_dist <= max_dist:
                # Merge: take the two farthest endpoints
                points = [(x1a, y1a), (x1b, y1b), (x2a, y2a), (x2b, y2b)]
                max_dist_pair = 0
                best_pair = (0, 1)
                for p in range(4):
                    for q in range(p + 1, 4):
                        d = math.sqrt((points[p][0] - points[q][0])**2 + (points[p][1] - points[q][1])**2)
                        if d > max_dist_pair:
                            max_dist_pair = d
                            best_pair = (p, q)
                
                merged_line = np.array([points[best_pair[0]][0], points[best_pair[0]][1],
                                       points[best_pair[1]][0], points[best_pair[1]][1]], dtype=np.float32)
                used[j] = True
                merged_with_any = True
        
        # Store as (1, 1, 4) to match LSD format
        merged.append(merged_line.reshape(1, 1, 4))
        used[i] = True
    
    if len(merged) == 0:
        return lines
    
    # Concatenate and ensure correct shape: (N, 1, 4)
    result = np.concatenate(merged, axis=0)
    return result


def main():
    args = parse_args()
    
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.input}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(args.output), fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open writer: {args.output}")
    
    # Create LSD line detector
    # OpenCV's createLineSegmentDetector signature:
    # createLineSegmentDetector(refine, scale, sigma_scale, quant, ang_th, log_eps, density_th, n_bins)
    log_eps_val = args.lsd_log_eps if args.lsd_log_eps >= 0 else 0.0
    lsd = cv2.createLineSegmentDetector(
        cv2.LSD_REFINE_STD,
        args.lsd_scale,
        args.lsd_sigma,
        args.lsd_quant,
        args.lsd_ang_th,
        log_eps_val,
        args.lsd_density_th,
        args.lsd_n_bins
    )
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        if args.max_frames and frame_idx > args.max_frames:
            break
        
        # Filter white-ish pixels
        white_mask = filter_white_pixels(
            frame,
            white_threshold=args.white_threshold,
            min_brightness=args.min_brightness,
            saturation_max=args.saturation_max
        )
        
        # Fill gaps in the white mask
        if args.gap_fill_dilate > 0 or args.gap_fill_close > 0:
            white_mask = fill_gaps(white_mask, args.gap_fill_dilate, args.gap_fill_close)
        
        # Detect lines using LSD on the white mask
        lines, width, prec, nfa = lsd.detect(white_mask)
        
        # Merge close line segments
        if args.merge_lines_dist > 0 and lines is not None and len(lines) > 0:
            lines = merge_line_segments(lines, args.merge_lines_dist, args.merge_lines_angle_deg)
        
        # Create output frame
        if args.show_lines_only:
            output_frame = np.zeros_like(frame)
        else:
            output_frame = np.zeros_like(frame)
            output_frame[white_mask > 0] = (255, 255, 255)  # White pixels
        
        # Draw detected lines in green
        if lines is not None and len(lines) > 0:
            for line in lines:
                # LSD format is (1, 4) or (1, 1, 4), extract coordinates
                coords = line[0] if line.ndim >= 2 else line
                x1, y1, x2, y2 = coords.astype(int)
                cv2.line(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)
        
        out.write(output_frame)
        
        if frame_idx % 30 == 0:
            line_count = len(lines) if lines is not None else 0
            print(f"Processed {frame_idx} frames... (lines detected: {line_count})", flush=True)
        
        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx} frames...", flush=True)
    
    cap.release()
    out.release()
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
