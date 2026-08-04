#!/usr/bin/env python3
"""
Detect edges and lines in a video.

For each frame:
  - Canny edge detection
  - Gradient orientation per edge pixel, clustered into bins
  - Probabilistic Hough lines per orientation cluster
  - Keep the top 50 longest segments
  - Write an output video containing the edge mask (what Hough sees) with the
    lines drawn on top
  - Optional: write a debug video showing orientation clusters in different colors

Usage:
  python top_view_pipeline/line_edge_detector.py --input input.mp4 \
      --output output_lines.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edge + robust line detector")
    parser.add_argument(
        "--input", "-i", required=True, type=Path, help="Path to input video"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        help="Path to output video (default: <input>_lines.mp4)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=50,
        help="Number of longest lines to keep per frame",
    )
    parser.add_argument(
        "--canny",
        nargs=2,
        type=float,
        default=(50, 150),
        metavar=("LOW", "HIGH"),
        help="Canny thresholds (low high)",
    )
    parser.add_argument(
        "--hough-threshold",
        type=int,
        default=80,
        help="Accumulator threshold for HoughLinesP",
    )
    parser.add_argument(
        "--min-line-length",
        type=int,
        default=30,
        help="Minimum line length for HoughLinesP",
    )
    parser.add_argument(
        "--max-line-gap",
        type=int,
        default=10,
        help="Maximum gap between segments for HoughLinesP",
    )
    parser.add_argument(
        "--blur",
        type=int,
        default=5,
        help="Gaussian blur kernel size before Canny (0 to disable)",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=0,
        help="Optional dilation (kernel size in px) on edge mask before Hough; 0 to disable",
    )
    parser.add_argument(
        "--orientation-bins",
        type=int,
        default=8,
        help="Number of orientation bins to cluster edges before Hough",
    )
    parser.add_argument(
        "--max-lines-in-cluster",
        type=int,
        default=50,
        help="Max lines to keep per orientation cluster before global filtering",
    )
    parser.add_argument(
        "--clip-bottom-pixels",
        type=int,
        default=0,
        help="Pixels to clip from the bottom of each frame before processing",
    )
    parser.add_argument(
        "--min-line-coverage",
        type=float,
        default=0.6,
        help="Minimum fraction of edge pixels along a detected segment to keep it",
    )
    parser.add_argument(
        "--debug-clusters-output",
        type=Path,
        help="Optional path to save a debug video visualizing orientation clusters",
    )
    return parser.parse_args()


def preprocess_gray_and_edges(
    img: np.ndarray, blur: int, t_low: float, t_high: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return blurred grayscale and its Canny edges."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if blur > 1:
        gray = cv2.GaussianBlur(gray, (blur | 1, blur | 1), 0)
    edges = cv2.Canny(gray, t_low, t_high)
    return gray, edges


def hough_lines(
    edges: np.ndarray,
    threshold: int,
    min_len: int,
    max_gap: int,
) -> List[Tuple[int, int, int, int]]:
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=threshold,
        minLineLength=min_len,
        maxLineGap=max_gap,
    )
    if lines is None:
        return []
    # flatten array of shape (N,1,4) -> list of tuples
    return [tuple(map(int, l[0])) for l in lines]


def line_length(seg: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    return float(np.hypot(x2 - x1, y2 - y1))


def line_coverage(seg: Tuple[int, int, int, int], edges: np.ndarray) -> float:
    """
    Estimate coverage of a line segment by edge pixels.
    We rasterize the segment on a mask and count overlap with the edge map.
    """
    x1, y1, x2, y2 = seg
    mask = np.zeros_like(edges, dtype=np.uint8)
    cv2.line(mask, (x1, y1), (x2, y2), 255, 1, lineType=cv2.LINE_AA)
    line_points = mask > 0
    if line_points.sum() == 0:
        return 0.0
    covered = (edges[line_points] > 0).sum()
    return float(covered) / float(line_points.sum())


def orientation_masks(gray: np.ndarray, edges: np.ndarray, n_bins: int) -> List[np.ndarray]:
    """
    Compute Sobel gradients to estimate orientation, then bin edge pixels.
    Returns a list of binary masks (uint8) for each orientation bin.
    """
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    angles = np.arctan2(sobely, sobelx)
    angles = np.mod(angles, np.pi)  # map to [0, pi)
    edge_mask = edges > 0

    masks: List[np.ndarray] = []
    bin_width = np.pi / n_bins
    for i in range(n_bins):
        lo = i * bin_width
        hi = (i + 1) * bin_width
        if i == n_bins - 1:
            sel = edge_mask & (angles >= lo) & (angles <= hi)
        else:
            sel = edge_mask & (angles >= lo) & (angles < hi)
        masks.append((sel.astype(np.uint8)) * 255)
    return masks




def process_video(
    input_path: Path,
    output_path: Path,
    max_lines: int,
    canny_low: float,
    canny_high: float,
    hough_thresh: int,
    min_line_length: int,
    max_line_gap: int,
    blur: int,
    dilate: int,
    orientation_bins: int,
    min_line_coverage: float,
    max_lines_in_cluster: int,
    clip_bottom_pixels: int,
    debug_clusters_output: Optional[Path],
) -> None:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if clip_bottom_pixels > 0:
        height = max(1, height - clip_bottom_pixels)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open writer for: {output_path}")

    cluster_writer: Optional[cv2.VideoWriter] = None
    if debug_clusters_output is not None:
        cluster_writer = cv2.VideoWriter(str(debug_clusters_output), fourcc, fps, (width, height))
        if not cluster_writer.isOpened():
            cap.release()
            writer.release()
            raise RuntimeError(f"Could not open cluster writer for: {debug_clusters_output}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if clip_bottom_pixels > 0:
            frame = frame[:-clip_bottom_pixels, :, :]

        gray, edges = preprocess_gray_and_edges(frame, blur=blur, t_low=canny_low, t_high=canny_high)
        if dilate and dilate > 0:
            k = dilate | 1  # force odd kernel
            edges = cv2.dilate(edges, np.ones((k, k), np.uint8), iterations=1)
        masks = orientation_masks(gray, edges, orientation_bins)
        segments_all: List[Tuple[int, int, int, int]] = []
        for ci, m in enumerate(masks):
            segs = hough_lines(
                m,
                threshold=hough_thresh,
                min_len=min_line_length,
                max_gap=max_line_gap,
            )
            segs = sorted(segs, key=line_length, reverse=True)[:max_lines_in_cluster]
            segments_all.extend(segs)

        # Consider only the longest candidates to save work
        segments_all = sorted(segments_all, key=line_length, reverse=True)[:max_lines]

        # Filter by coverage and keep longest after filtering
        kept = [seg for seg in segments_all if line_coverage(seg, edges) >= min_line_coverage]
        kept = sorted(kept, key=line_length, reverse=True)[:max_lines]
        segments_all = kept

        # Output is the edge mask (what we feed to line detection) with lines overlayed
        edge_viz = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        for (x1, y1, x2, y2) in segments_all:
            cv2.line(edge_viz, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)

        writer.write(edge_viz)

        if cluster_writer is not None:
            # Simple color palette for bins
            palette = [
                (255, 0, 0),
                (0, 255, 0),
                (0, 0, 255),
                (255, 255, 0),
                (255, 0, 255),
                (0, 255, 255),
                (128, 128, 0),
                (128, 0, 128),
            ]
            cluster_viz = np.zeros((edges.shape[0], edges.shape[1], 3), dtype=np.uint8)
            for idx, m in enumerate(masks):
                color = palette[idx % len(palette)]
                cluster_viz[m > 0] = color
            cluster_writer.write(cluster_viz)
        frame_idx += 1

    cap.release()
    writer.release()
    if cluster_writer is not None:
        cluster_writer.release()


def main() -> None:
    args = parse_args()
    input_path: Path = args.input
    output_path: Path = args.output or input_path.with_stem(input_path.stem + "_lines")

    process_video(
        input_path=input_path,
        output_path=output_path,
        max_lines=args.max_lines,
        canny_low=args.canny[0],
        canny_high=args.canny[1],
        hough_thresh=args.hough_threshold,
        min_line_length=args.min_line_length,
        max_line_gap=args.max_line_gap,
        blur=args.blur,
        dilate=args.dilate,
        orientation_bins=args.orientation_bins,
        min_line_coverage=args.min_line_coverage,
        max_lines_in_cluster=args.max_lines_in_cluster,
        clip_bottom_pixels=args.clip_bottom_pixels,
        debug_clusters_output=args.debug_clusters_output,
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
