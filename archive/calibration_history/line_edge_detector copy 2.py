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
import math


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
        "--merge-angle-deg",
        type=float,
        default=8.0,
        help="Max angle difference (degrees) to consider lines as the same for merging",
    )
    parser.add_argument(
        "--merge-dist",
        type=float,
        default=4.0,
        help="Max perpendicular distance (pixels) to consider lines as the same for merging",
    )
    parser.add_argument(
        "--merge-band",
        type=int,
        default=4,
        help="Half-width (pixels) of band around segments to collect edge points for RANSAC merge",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=12.0,
        help="Max gap along direction (pixels) to consider segments overlapping for merging",
    )
    parser.add_argument(
        "--merge-ransac-iters",
        type=int,
        default=200,
        help="RANSAC iterations when merging segments inside a cluster",
    )
    parser.add_argument(
        "--merge-ransac-thresh",
        type=float,
        default=2.0,
        help="Inlier distance threshold (pixels) for merge RANSAC",
    )
    parser.add_argument(
        "--merge-ransac-min-inlier-ratio",
        type=float,
        default=0.3,
        help="Minimum inlier ratio to accept a merged line in RANSAC",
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
    parser.add_argument(
        "--log-merge",
        action="store_true",
        help="Print merge/RANSAC debug info per frame/cluster",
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


def segment_angle(seg: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    return math.atan2((y2 - y1), (x2 - x1))


def segment_midpoint(seg: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = seg
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def line_normal_form(seg: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    """
    Return normalized (a,b,c) for line ax + by + c = 0.
    """
    x1, y1, x2, y2 = seg
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return 0.0, 0.0, 0.0
    a = -dy / norm
    b = dx / norm
    c = -(a * x1 + b * y1)
    return a, b, c


def segments_close(
    s1: Tuple[int, int, int, int],
    s2: Tuple[int, int, int, int],
    angle_tol: float,
    dist_tol: float,
    gap_tol: float,
) -> bool:
    """
    Heuristic to decide if two segments likely belong to the same line.
    """
    ang1, ang2 = segment_angle(s1), segment_angle(s2)
    if min(abs(ang1 - ang2), math.pi - abs(ang1 - ang2)) > angle_tol:
        return False

    a1, b1, c1 = line_normal_form(s1)
    a2, b2, c2 = line_normal_form(s2)
    if a1 == b1 == 0.0 or a2 == b2 == 0.0:
        return False

    # perpendicular distance between lines
    dist = abs(c1 - c2) / max(1e-6, math.hypot(a1, b1))
    if dist > dist_tol:
        return False

    # check projection overlap/gap along direction
    def proj_range(seg, dir_vec):
        x1, y1, x2, y2 = seg
        d = dir_vec
        p1 = x1 * d[0] + y1 * d[1]
        p2 = x2 * d[0] + y2 * d[1]
        return (min(p1, p2), max(p1, p2))

    dir_vec = (math.cos(ang1), math.sin(ang1))
    r1 = proj_range(s1, dir_vec)
    r2 = proj_range(s2, dir_vec)
    gap = max(0.0, max(r1[0], r2[0]) - min(r1[1], r2[1]))
    return gap <= gap_tol


def gather_points_for_group(
    segments: List[Tuple[int, int, int, int]],
    edges: np.ndarray,
    band: int,
) -> np.ndarray:
    """
    Collect edge points within a band around the segments' bounding box.
    """
    if not segments:
        return np.zeros((0, 2), dtype=np.float32)
    xs, ys = [], []
    for (x1, y1, x2, y2) in segments:
        xs.extend([x1, x2])
        ys.extend([y1, y2])
    x_min = max(0, min(xs) - band)
    x_max = min(edges.shape[1] - 1, max(xs) + band)
    y_min = max(0, min(ys) - band)
    y_max = min(edges.shape[0] - 1, max(ys) + band)
    roi = edges[y_min : y_max + 1, x_min : x_max + 1]
    ys_roi, xs_roi = np.nonzero(roi)
    if len(xs_roi) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts = np.stack([xs_roi + x_min, ys_roi + y_min], axis=1).astype(np.float32)
    return pts


def ransac_line_fit(
    pts: np.ndarray, n_iter: int, thresh: float, min_inliers: int
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Robustly fit a line to points. Returns (anchor, direction_unit, inlier_mask).
    """
    if pts.shape[0] < 2:
        return None
    best = None
    idxs = np.arange(pts.shape[0])
    for _ in range(n_iter):
        i1, i2 = np.random.choice(idxs, 2, replace=False)
        p1, p2 = pts[i1], pts[i2]
        v = p2 - p1
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            continue
        v_unit = v / norm
        a, b = -v_unit[1], v_unit[0]
        c = -(a * p1[0] + b * p1[1])
        dists = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
        mask = dists <= thresh
        count = int(mask.sum())
        if count >= min_inliers and (best is None or count > best[3]):
            best = (p1, v_unit, mask, count)
    if best is None:
        return None
    return best[0], best[1], best[2]


def merge_segments_with_ransac(
    segs: List[Tuple[int, int, int, int]],
    edges: np.ndarray,
    angle_tol: float,
    dist_tol: float,
    gap_tol: float,
    band: int,
    ransac_iters: int,
    ransac_thresh: float,
    min_inliers_ratio: float,
    log_merge: bool = False,
    log_prefix: str = "",
) -> List[Tuple[int, int, int, int]]:
    """
    Group close/collinear segments, fit a robust line per group, return merged segments.
    """
    if not segs:
        return []
    # simple agglomerative grouping
    groups: List[List[Tuple[int, int, int, int]]] = []
    used = [False] * len(segs)
    for i, s in enumerate(segs):
        if used[i]:
            continue
        used[i] = True
        group = [s]
        for j in range(i + 1, len(segs)):
            if used[j]:
                continue
            if segments_close(s, segs[j], angle_tol, dist_tol, gap_tol):
                used[j] = True
                group.append(segs[j])
        groups.append(group)

    merged: List[Tuple[int, int, int, int]] = []
    for g in groups:
        pts = gather_points_for_group(g, edges, band=band)
        if pts.shape[0] < 2:
            if log_merge:
                print(f"{log_prefix} skip group (points={pts.shape[0]})")
            continue
        min_inliers = max(2, int(min_inliers_ratio * pts.shape[0]))
        fit = ransac_line_fit(pts, n_iter=ransac_iters, thresh=ransac_thresh, min_inliers=min_inliers)
        if fit is None:
            if log_merge:
                print(f"{log_prefix} ransac failed (points={pts.shape[0]}, min_inliers={min_inliers})")
            continue
        anchor, direction, mask = fit
        inliers = pts[mask]
        rel = inliers - anchor
        proj = rel @ direction
        t_min, t_max = proj.min(), proj.max()
        p1 = anchor + direction * t_min
        p2 = anchor + direction * t_max
        merged.append(
            (
                int(round(p1[0])),
                int(round(p1[1])),
                int(round(p2[0])),
                int(round(p2[1])),
            )
        )
        if log_merge:
            print(
                f"{log_prefix} merged group: pts={pts.shape[0]} inliers={int(mask.sum())} "
                f"len={line_length(merged[-1]):.1f}"
            )
    return merged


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
    merge_angle: float,
    merge_dist: float,
    merge_band: int,
    merge_gap: float,
    merge_ransac_iters: int,
    merge_ransac_thresh: float,
    merge_ransac_min_inlier_ratio: float,
    log_merge: bool,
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
            # merge close/collinear segments within the cluster
            segs = merge_segments_with_ransac(
                segs,
                edges,
                angle_tol=math.radians(merge_angle),
                dist_tol=merge_dist,
                gap_tol=merge_gap,
                band=merge_band,
                ransac_iters=merge_ransac_iters,
                ransac_thresh=merge_ransac_thresh,
                min_inliers_ratio=merge_ransac_min_inlier_ratio,
                log_merge=log_merge,
                log_prefix=f"[frame {frame_idx} cluster {ci}]",
            )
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
        merge_angle=args.merge_angle_deg,
        merge_dist=args.merge_dist,
        merge_band=args.merge_band,
        merge_gap=args.merge_gap,
        merge_ransac_iters=args.merge_ransac_iters,
        merge_ransac_thresh=args.merge_ransac_thresh,
        merge_ransac_min_inlier_ratio=args.merge_ransac_min_inlier_ratio,
        log_merge=args.log_merge,
        debug_clusters_output=args.debug_clusters_output,
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
