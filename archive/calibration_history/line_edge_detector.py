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
        "--sobel-ksize",
        type=int,
        default=3,
        help="Sobel kernel size (odd, >=1) used for orientation computation",
    )
    parser.add_argument(
        "--orientation-bins",
        type=int,
        default=8,
        help="Number of orientation bins to cluster edges before Hough",
    )
    parser.add_argument(
        "--max-ori-bins-taken",
        type=int,
        default=0,
        help="Take only the top-N orientation bins by edge pixel count (0 = all)",
    )
    parser.add_argument(
        "--max-lines-in-cluster",
        type=int,
        default=50,
        help="Max lines to keep per orientation cluster before global filtering",
    )
    parser.add_argument(
        "--cluster-suppress-angle-deg",
        type=float,
        default=6.0,
        help="Angle tolerance (deg) to treat two lines as similar within a cluster",
    )
    parser.add_argument(
        "--cluster-suppress-dist",
        type=float,
        default=6.0,
        help="Perpendicular distance tolerance (px) to treat two lines as similar",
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
        "--primary-line-shift",
        type=float,
        default=10.0,
        help="Pixels to shift horizontal up and vertical right when building primary mask",
    )
    parser.add_argument(
        "--mask-boundary-trim",
        type=int,
        default=2,
        help="Erode mask by this many pixels to avoid boundary artifacts in masked edge detection",
    )
    parser.add_argument(
        "--baseline-intersection-dist",
        type=float,
        default=5.0,
        help="Max distance (px) from baseline to accept an intersection",
    )
    parser.add_argument(
        "--no-save-videos",
        dest="save_videos",
        action="store_false",
        help="If set, skip writing all output videos",
    )
    parser.set_defaults(save_videos=True)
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


def segment_angle(seg: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    return math.atan2((y2 - y1), (x2 - x1))


def line_normal_form(seg: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    """Return normalized (a,b,c) for line ax + by + c = 0."""
    x1, y1, x2, y2 = seg
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return 0.0, 0.0, 0.0
    a = -dy / norm
    b = dx / norm
    c = -(a * x1 + b * y1)
    return a, b, c


def _point_to_segment_distance(px: float, py: float, seg: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    vx, vy = x2 - x1, y2 - y1
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq == 0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * vx + (py - y1) * vy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * vx
    proj_y = y1 + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def _segments_distance(s1: Tuple[int, int, int, int], s2: Tuple[int, int, int, int]) -> float:
    # If they intersect, distance is 0
    def ccw(ax, ay, bx, by, cx, cy):
        return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)

    x1, y1, x2, y2 = s1
    x3, y3, x4, y4 = s2
    intersect = (ccw(x1, y1, x3, y3, x4, y4) != ccw(x2, y2, x3, y3, x4, y4)) and (
        ccw(x1, y1, x2, y2, x3, y3) != ccw(x1, y1, x2, y2, x4, y4)
    )
    if intersect:
        return 0.0
    # otherwise min of endpoint-to-segment distances
    dists = [
        _point_to_segment_distance(x1, y1, s2),
        _point_to_segment_distance(x2, y2, s2),
        _point_to_segment_distance(x3, y3, s1),
        _point_to_segment_distance(x4, y4, s1),
    ]
    return min(dists)


def lines_similar(
    s1: Tuple[int, int, int, int],
    s2: Tuple[int, int, int, int],
    angle_tol: float,
    dist_tol: float,
) -> bool:
    """
    Check if two segments are similar in orientation and position.
    Conditions:
      - angle difference within angle_tol
      - finite segment-to-segment distance <= dist_tol (length-aware)
    """
    ang1, ang2 = segment_angle(s1), segment_angle(s2)
    ang_diff = min(abs(ang1 - ang2), math.pi - abs(ang1 - ang2))
    if ang_diff > angle_tol:
        return False

    dist = _segments_distance(s1, s2)
    return dist <= dist_tol


def line_intersection(l1: Tuple[float, float, float], l2: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
    """Return intersection point of two lines in normal form, or None if parallel."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-8:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return (x, y)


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


def find_baseline_intersections_single_frame(
    frame: np.ndarray,
    canny_low: float = 40,
    canny_high: float = 120,
    blur: int = 3,
    dilate: int = 3,
    sobel_ksize: int = 3,
    min_line_length: int = 15,
    max_line_gap: int = 80,
    hough_thresh: int = 40,
    max_lines: int = 350,
    min_line_coverage: float = 0.6,
    cluster_suppress_angle_deg: float = 8.0,
    cluster_suppress_dist: float = 8.0,
    primary_angle_tol_deg: float = 8.0,
    mask_boundary_trim: int = 2,
    primary_line_shift: float = 20.0,
    baseline_intersection_dist: float = 5.0,
) -> List[Tuple[float, float]]:
    """
    Run the masked pass on a single frame and return intersections that lie on the baseline (primary horizontal).
    """
    gray, edges = preprocess_gray_and_edges(frame, blur=blur, t_low=canny_low, t_high=canny_high)
    if dilate and dilate > 0:
        k = dilate | 1
        edges = cv2.dilate(edges, np.ones((k, k), np.uint8), iterations=1)
    ksize = max(1, sobel_ksize | 1)

    # First-pass lines -> primary pair
    masks = orientation_masks(gray, edges, n_bins=20, sobel_ksize=ksize)
    segments_all: List[Tuple[int, int, int, int]] = []
    for m in masks:
        segs = hough_lines(
            m,
            threshold=hough_thresh,
            min_len=min_line_length,
            max_gap=max_line_gap,
        )
        segs = sorted(segs, key=line_length, reverse=True)
        kept_cluster: List[Tuple[int, int, int, int]] = []
        for seg in segs:
            if all(
                not lines_similar(seg, k, math.radians(cluster_suppress_angle_deg), cluster_suppress_dist)
                for k in kept_cluster
            ):
                kept_cluster.append(seg)
            if len(kept_cluster) >= 6:
                break
        segments_all.extend(kept_cluster)
    segments_all = sorted(segments_all, key=line_length, reverse=True)[:max_lines]
    segments_all = [s for s in segments_all if line_coverage(s, edges) >= min_line_coverage]

    primary_pair = None
    if len(segments_all) >= 2:
        sorted_lines = sorted(segments_all, key=line_length, reverse=True)
        angs = [segment_angle(s) % math.pi for s in sorted_lines]
        for i, seg_a in enumerate(sorted_lines):
            ang_a = angs[i]
            for j in range(i + 1, len(sorted_lines)):
                ang_b = angs[j]
                ang_diff = abs(ang_a - ang_b)
                ang_diff = min(ang_diff, math.pi - ang_diff)
                if ang_diff > math.radians(primary_angle_tol_deg):
                    primary_pair = (seg_a, sorted_lines[j])
                    break
            if primary_pair:
                break
    if primary_pair is None:
        return []

    # Build mask from primary pair (same as pipeline)
    def is_horizontal(seg):
        ang = abs(segment_angle(seg))
        ang = min(ang, math.pi - ang)
        return ang < (math.pi / 4)

    h_line, v_line = primary_pair
    if not is_horizontal(h_line):
        h_line, v_line = v_line, h_line
    a_h, b_h, c_h = line_normal_form(h_line)
    a_v, b_v, c_v = line_normal_form(v_line)

    Ys, Xs = np.indices((edges.shape[0], edges.shape[1]))

    def oriented_coeffs(a, b, c, shift, prefer_dir: Tuple[float, float]):
        dot = a * prefer_dir[0] + b * prefer_dir[1]
        sign = 1.0 if dot >= 0 else -1.0
        return a, b, c + sign * shift, sign

    a_hs, b_hs, c_hs, sign_h_pref = oriented_coeffs(a_h, b_h, c_h, primary_line_shift, (0.0, 1.0))
    a_vs, b_vs, c_vs, sign_v_pref = oriented_coeffs(a_v, b_v, c_v, primary_line_shift, (-1.0, 0.0))

    mask_h = sign_h_pref * (a_hs * Xs + b_hs * Ys + c_hs) >= 0
    mask_v = sign_v_pref * (a_vs * Xs + b_vs * Ys + c_vs) >= 0
    mask = mask_h & mask_v
    if mask_boundary_trim > 0:
        ksz = mask_boundary_trim * 2 + 1
        kernel = np.ones((ksz, ksz), np.uint8)
        mask_inner = cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    else:
        mask_inner = mask

    masked_edges = cv2.bitwise_and(edges, edges, mask=mask_inner.astype(np.uint8) * 255)

    # Masked pass Hough + coverage + primary-angle + suppression
    segs = hough_lines(
        masked_edges,
        threshold=hough_thresh,
        min_len=min_line_length,
        max_gap=max_line_gap,
    )
    ang_primary = [segment_angle(s) % math.pi for s in primary_pair]
    segs_cov = []
    if segs:
        segs = sorted(segs, key=line_length, reverse=True)
        for s in segs:
            if line_length(s) < min_line_length:
                continue
            if line_coverage(s, masked_edges) < min_line_coverage:
                continue
            segs_cov.append(s)

    primary_filtered: List[Tuple[int, int, int, int]] = []
    ang_tol = math.radians(primary_angle_tol_deg)
    for s in segs_cov:
        a = segment_angle(s) % math.pi
        if any(min(abs(a - ap), math.pi - abs(a - ap)) <= ang_tol for ap in ang_primary):
            primary_filtered.append(s)

    suppressed: List[Tuple[int, int, int, int]] = []
    for s in primary_filtered:
        if all(
            not lines_similar(s, k, math.radians(cluster_suppress_angle_deg), cluster_suppress_dist)
            for k in suppressed
        ):
            suppressed.append(s)
        if len(suppressed) >= max_lines:
            break

    # Intersections and baseline filtering
    intersections: List[Tuple[float, float]] = []
    if len(suppressed) >= 2:
        lines_coeffs = [line_normal_form(seg) for seg in suppressed]
        n_lines = len(suppressed)
        for i in range(n_lines):
            for j in range(i + 1, n_lines):
                inter = line_intersection(lines_coeffs[i], lines_coeffs[j])
                if inter is None:
                    continue
                x, y = inter
                if 0 <= x < masked_edges.shape[1] and 0 <= y < masked_edges.shape[0]:
                    intersections.append((x, y))
    # dedupe
    deduped: List[Tuple[float, float]] = []
    min_sep = 5.0
    for p in intersections:
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > min_sep * min_sep for q in deduped):
            deduped.append(p)

    # Baseline intersections: use the more vertical primary line and intersect with all suppressed lines
    baseline_pts: List[Tuple[float, float]] = []
    def is_horizontal(seg):
        ang = abs(segment_angle(seg))
        ang = min(ang, math.pi - ang)
        return ang < (math.pi / 4)

    baseline_seg = primary_pair[0]
    if is_horizontal(baseline_seg):
        baseline_seg = primary_pair[1]
    baseline_coeffs = line_normal_form(baseline_seg)

    if suppressed:
        lines_coeffs = [line_normal_form(seg) for seg in suppressed]
        for coeffs in lines_coeffs:
            inter = line_intersection(baseline_coeffs, coeffs)
            if inter is None:
                continue
            x, y = inter
            if 0 <= x < masked_edges.shape[1] and 0 <= y < masked_edges.shape[0]:
                baseline_pts.append((x, y))
    return baseline_pts


def orientation_masks(gray: np.ndarray, edges: np.ndarray, n_bins: int, sobel_ksize: int) -> List[np.ndarray]:
    """
    Compute Sobel gradients to estimate orientation, then bin edge pixels.
    Returns a list of binary masks (uint8) for each orientation bin.
    """
    k = max(1, sobel_ksize | 1)  # force odd, at least 1
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=k)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=k)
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
    sobel_ksize: int,
    max_ori_bins_taken: int,
    min_line_coverage: float,
    max_lines_in_cluster: int,
    cluster_suppress_angle: float,
    cluster_suppress_dist: float,
    clip_bottom_pixels: int,
    primary_line_shift: float,
    mask_boundary_trim: int,
    baseline_intersection_dist: float,
    save_videos: bool,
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

    masked_output_path = output_path.with_stem(output_path.stem + "_masked")
    masked_writer = cv2.VideoWriter(str(masked_output_path), fourcc, fps, (width, height))
    if not masked_writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_output_path}")

    masked_lines_output_path = output_path.with_stem(output_path.stem + "_masked_lines")
    masked_lines_writer = cv2.VideoWriter(str(masked_lines_output_path), fourcc, fps, (width, height))
    if not masked_lines_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_lines_output_path}")

    masked_clusters_output_path = output_path.with_stem(output_path.stem + "_masked_clusters")
    masked_clusters_writer = cv2.VideoWriter(str(masked_clusters_output_path), fourcc, fps, (width, height))
    if not masked_clusters_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_clusters_output_path}")

    lines_candidates_output_path = output_path.with_stem(output_path.stem + "_lines_candidates")
    lines_candidates_writer = cv2.VideoWriter(str(lines_candidates_output_path), fourcc, fps, (width, height))
    if not lines_candidates_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        masked_clusters_writer.release()
        raise RuntimeError(f"Could not open writer for: {lines_candidates_output_path}")

    masked_lines_candidates_output_path = output_path.with_stem(output_path.stem + "_masked_lines_candidates")
    masked_lines_candidates_writer = cv2.VideoWriter(str(masked_lines_candidates_output_path), fourcc, fps, (width, height))
    if not masked_lines_candidates_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        masked_clusters_writer.release()
        lines_candidates_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_lines_candidates_output_path}")

    masked_corners_output_path = output_path.with_stem(output_path.stem + "_masked_corners")
    masked_corners_writer = cv2.VideoWriter(str(masked_corners_output_path), fourcc, fps, (width, height))
    if not masked_corners_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        masked_clusters_writer.release()
        lines_candidates_writer.release()
        masked_lines_candidates_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_corners_output_path}")

    masked_lines_primary_output_path = output_path.with_stem(output_path.stem + "_masked_lines_primary")
    masked_lines_primary_writer = cv2.VideoWriter(str(masked_lines_primary_output_path), fourcc, fps, (width, height))
    if not masked_lines_primary_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        masked_clusters_writer.release()
        lines_candidates_writer.release()
        masked_lines_candidates_writer.release()
        masked_corners_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_lines_primary_output_path}")

    masked_lines_primary_supp_output_path = output_path.with_stem(output_path.stem + "_masked_lines_primary_suppressed")
    masked_lines_primary_supp_writer = cv2.VideoWriter(str(masked_lines_primary_supp_output_path), fourcc, fps, (width, height))
    if not masked_lines_primary_supp_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        masked_clusters_writer.release()
        lines_candidates_writer.release()
        masked_lines_candidates_writer.release()
        masked_corners_writer.release()
        masked_lines_primary_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_lines_primary_supp_output_path}")

    masked_baseline_intersections_output_path = output_path.with_stem(output_path.stem + "_masked_baseline_intersections")
    masked_baseline_intersections_writer = cv2.VideoWriter(str(masked_baseline_intersections_output_path), fourcc, fps, (width, height))
    if not masked_baseline_intersections_writer.isOpened():
        cap.release()
        writer.release()
        masked_writer.release()
        masked_lines_writer.release()
        masked_clusters_writer.release()
        lines_candidates_writer.release()
        masked_lines_candidates_writer.release()
        masked_corners_writer.release()
        masked_lines_primary_writer.release()
        masked_lines_primary_supp_writer.release()
        raise RuntimeError(f"Could not open writer for: {masked_baseline_intersections_output_path}")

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
        ksize = max(1, sobel_ksize | 1)
        masks = orientation_masks(gray, edges, orientation_bins, ksize)
        counts = [int(m.sum()) for m in masks]
        if max_ori_bins_taken and max_ori_bins_taken > 0:
            top_idx = sorted(range(len(masks)), key=lambda i: counts[i], reverse=True)[
                : max_ori_bins_taken
            ]
            print(f"[frame {frame_idx}] bin counts (all): {counts}")
            print(f"[frame {frame_idx}] using bins: {top_idx}")
            masks = [masks[i] for i in top_idx]
        segments_all: List[Tuple[int, int, int, int]] = []
        for ci, m in enumerate(masks):
            segs = hough_lines(
                m,
                threshold=hough_thresh,
                min_len=min_line_length,
                max_gap=max_line_gap,
            )
            segs = sorted(segs, key=line_length, reverse=True)
            kept_cluster: List[Tuple[int, int, int, int]] = []
            for seg in segs:
                if all(
                    not lines_similar(seg, k, cluster_suppress_angle, cluster_suppress_dist)
                    for k in kept_cluster
                ):
                    kept_cluster.append(seg)
                if len(kept_cluster) >= max_lines_in_cluster:
                    break
            segs = kept_cluster
            if kept_cluster:
                kept_angles = [round(math.degrees(segment_angle(s)), 1) for s in kept_cluster]
                kept_lens = [round(line_length(s), 1) for s in kept_cluster]
                print(f"[frame {frame_idx} cluster {ci}] kept {len(kept_cluster)} lines "
                      f"angles={kept_angles} lens={kept_lens}")
            segments_all.extend(segs)

        # Consider only the longest candidates to save work
        segments_all = sorted(segments_all, key=line_length, reverse=True)[:max_lines]

        # Filter by coverage and keep longest after filtering
        kept = [seg for seg in segments_all if line_coverage(seg, edges) >= min_line_coverage]
        kept = sorted(kept, key=line_length, reverse=True)[:max_lines]
        segments_all = kept

        # Identify two longest lines with orientation difference > 90 deg
        primary_pair = None
        if len(segments_all) >= 2:
            sorted_lines = sorted(segments_all, key=line_length, reverse=True)
            angs = [segment_angle(s) % math.pi for s in sorted_lines]
            for i, seg_a in enumerate(sorted_lines):
                ang_a = angs[i]
                for j in range(i + 1, len(sorted_lines)):
                    ang_b = angs[j]
                    ang_diff = abs(ang_a - ang_b)
                    ang_diff = min(ang_diff, math.pi - ang_diff)
                    if ang_diff > (math.pi / 9.0):
                        primary_pair = (seg_a, sorted_lines[j])
                        print(
                            f"[frame {frame_idx}] primary pair found: "
                            f"len1={line_length(seg_a):.1f}, len2={line_length(sorted_lines[j]):.1f}, "
                            f"ang1_deg={math.degrees(ang_a):.1f}, ang2_deg={math.degrees(ang_b):.1f}, "
                            f"ang_diff_deg={math.degrees(ang_diff):.1f}"
                        )
                        break
                if primary_pair:
                    break
        if primary_pair is None:
            print(f"[frame {frame_idx}] no primary pair found (angle > 90 deg)")

        # Output is the edge mask (what we feed to line detection) with lines overlayed
        edge_viz = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        primary_red, primary_blue = (0, 0, 255), (255, 0, 0)
        drawn_primary = set()
        if primary_pair:
            (r1, r2) = primary_pair
            cv2.line(edge_viz, (r1[0], r1[1]), (r1[2], r1[3]), primary_red, 2, lineType=cv2.LINE_AA)
            cv2.line(edge_viz, (r2[0], r2[1]), (r2[2], r2[3]), primary_blue, 2, lineType=cv2.LINE_AA)
            drawn_primary.add(r1)
            drawn_primary.add(r2)
        for seg in segments_all:
            if primary_pair and (seg == primary_pair[0] or seg == primary_pair[1]):
                continue
            x1, y1, x2, y2 = seg
            cv2.line(edge_viz, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)

        writer.write(edge_viz)
        # candidates visualization after suppression
        cand_viz = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        for seg in segments_all:
            x1, y1, x2, y2 = seg
            cv2.line(cand_viz, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)
        lines_candidates_writer.write(cand_viz)

        # Build masked frame based on primary pair half-planes
        masked_frame = np.zeros_like(frame)
        mask_inner = None
        if primary_pair:
            # classify orientation: pick the more horizontal and more vertical line
            def is_horizontal(seg):
                ang = abs(segment_angle(seg))
                ang = min(ang, math.pi - ang)
                return ang < (math.pi / 4)

            h_line, v_line = primary_pair
            if not is_horizontal(h_line):
                h_line, v_line = v_line, h_line

            # line coeffs
            a_h, b_h, c_h = line_normal_form(h_line)
            a_v, b_v, c_v = line_normal_form(v_line)

            # intersection of original lines; fallback to image center if parallel
            inter = line_intersection((a_h, b_h, c_h), (a_v, b_v, c_v))
            if inter is None:
                inter = (edges.shape[1] * 0.5, edges.shape[0] * 0.5)

            # shift lines along normals with chosen orientations:
            # horizontal: normal pointing down-ish (b > 0); vertical: normal pointing left-ish (a < 0)
            def oriented_coeffs(a, b, c, shift, prefer_dir: Tuple[float, float]):
                dot = a * prefer_dir[0] + b * prefer_dir[1]
                sign = 1.0 if dot >= 0 else -1.0
                return a, b, c + sign * shift, sign

            a_hs, b_hs, c_hs, sign_h_pref = oriented_coeffs(a_h, b_h, c_h, primary_line_shift, (0.0, 1.0))
            a_vs, b_vs, c_vs, sign_v_pref = oriented_coeffs(a_v, b_v, c_v, primary_line_shift, (-1.0, 0.0))

            Ys, Xs = np.indices((edges.shape[0], edges.shape[1]))
            # enforce keep below horizontal (y larger) and left of vertical (x smaller)
            mask_h = sign_h_pref * (a_hs * Xs + b_hs * Ys + c_hs) >= 0
            mask_v = sign_v_pref * (a_vs * Xs + b_vs * Ys + c_vs) >= 0
            mask = mask_h & mask_v

            # Trim boundary to avoid artifacts
            if mask_boundary_trim > 0:
                ksz = mask_boundary_trim * 2 + 1
                kernel = np.ones((ksz, ksz), np.uint8)
                mask_inner = cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
            else:
                mask_inner = mask

            masked_frame[mask_inner] = frame[mask_inner]
        masked_writer.write(masked_frame)

        # Second-pass line detection on masked_frame
        gray2, edges2 = preprocess_gray_and_edges(masked_frame, blur=blur, t_low=canny_low, t_high=canny_high)
        if dilate and dilate > 0:
            k = dilate | 1
            edges2 = cv2.dilate(edges2, np.ones((k, k), np.uint8), iterations=1)
        if mask_inner is not None:
            edges2 = cv2.bitwise_and(edges2, edges2, mask=mask_inner.astype(np.uint8) * 255)
        # Masked pass: detect lines once on full masked edge map (no orientation bins), then suppress by angle/dist
        segments_masked_raw: List[Tuple[int, int, int, int]] = []
        segs = hough_lines(
            edges2,
            threshold=hough_thresh,
            min_len=min_line_length,
            max_gap=max_line_gap,
        )
        ang_primary = []
        if primary_pair:
            for seg in primary_pair:
                ang_primary.append(segment_angle(seg) % math.pi)
        ang_tol = math.radians(8.0)

        if segs:
            segs = sorted(segs, key=line_length, reverse=True)
            # coverage filter before primary-angle filter and suppression
            segs_cov = [s for s in segs if line_length(s) >= min_line_length and line_coverage(s, edges2) >= min_line_coverage]
            # write candidates (coverage-passed only)
            cand_viz2 = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
            for seg in segs_cov:
                x1, y1, x2, y2 = seg
                cv2.line(cand_viz2, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)
            masked_lines_candidates_writer.write(cand_viz2)

            # primary-angle filtered only (no suppression) for separate output
            primary_filtered: List[Tuple[int, int, int, int]] = []
            for seg in segs_cov:
                if ang_primary:
                    a = segment_angle(seg) % math.pi
                    if not any(min(abs(a - ap), math.pi - abs(a - ap)) <= ang_tol for ap in ang_primary):
                        continue
                primary_filtered.append(seg)
            # write primary-filtered lines
            primary_viz = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
            for seg in primary_filtered:
                x1, y1, x2, y2 = seg
                cv2.line(primary_viz, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)
            masked_lines_primary_writer.write(primary_viz)

            # now suppress by angle/dist after primary filter
            suppressed: List[Tuple[int, int, int, int]] = []
            for seg in primary_filtered:
                if all(
                    not lines_similar(seg, k, cluster_suppress_angle, cluster_suppress_dist)
                    for k in suppressed
                ):
                    suppressed.append(seg)
                if len(suppressed) >= max_lines:
                    break
            segments_masked_raw.extend(suppressed)
            # write suppressed set
            primary_supp_viz = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
            for seg in suppressed:
                x1, y1, x2, y2 = seg
                cv2.line(primary_supp_viz, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)
            masked_lines_primary_supp_writer.write(primary_supp_viz)
        else:
            blank = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
            masked_lines_candidates_writer.write(blank)
            masked_lines_primary_writer.write(blank)
            masked_lines_primary_supp_writer.write(blank)

        edge_viz2 = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
        for (x1, y1, x2, y2) in segments_masked_raw:
            cv2.line(edge_viz2, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)
        masked_lines_writer.write(edge_viz2)
        cand_viz2 = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
        for seg in segments_masked_raw:
            x1, y1, x2, y2 = seg
            cv2.line(cand_viz2, (x1, y1), (x2, y2), (0, 255, 0), 2, lineType=cv2.LINE_AA)
        masked_lines_candidates_writer.write(cand_viz2)

        # Intersections of masked lines (infinite lines)
        intersections: List[Tuple[float, float]] = []
        n_lines = len(segments_masked_raw)
        if n_lines >= 2:
            lines_coeffs = [line_normal_form(seg) for seg in segments_masked_raw]
            for i in range(n_lines):
                for j in range(i + 1, n_lines):
                    a1, b1, c1 = lines_coeffs[i]
                    a2, b2, c2 = lines_coeffs[j]
                    det = a1 * b2 - a2 * b1
                    if abs(det) < 1e-6:
                        continue
                    inter = line_intersection((a1, b1, c1), (a2, b2, c2))
                    if inter is None:
                        continue
                    x, y = inter
                    if 0 <= x < edges2.shape[1] and 0 <= y < edges2.shape[0]:
                        intersections.append((x, y))
        # deduplicate nearby intersections
        deduped: List[Tuple[float, float]] = []
        min_sep = 5.0
        for p in intersections:
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > min_sep * min_sep for q in deduped):
                deduped.append(p)
        print(f"[frame {frame_idx}] masked intersections found: {len(deduped)}")
        inter_viz = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
        for x, y in deduped:
            cv2.circle(inter_viz, (int(round(x)), int(round(y))), 6, (0, 0, 255), thickness=-1, lineType=cv2.LINE_AA)
        masked_corners_writer.write(inter_viz)

        # Baseline intersections: intersect the baseline (take more vertical primary) with all suppressed lines
        baseline_pts: List[Tuple[float, float]] = []
        if primary_pair and len(suppressed) >= 1:
            def is_horizontal(seg):
                ang = abs(segment_angle(seg))
                ang = min(ang, math.pi - ang)
                return ang < (math.pi / 4)

            baseline_seg = primary_pair[0]
            if is_horizontal(baseline_seg):
                baseline_seg = primary_pair[1]
            baseline_coeffs = line_normal_form(baseline_seg)

            for seg in suppressed:
                coeffs = line_normal_form(seg)
                inter = line_intersection(baseline_coeffs, coeffs)
                if inter is None:
                    continue
                x, y = inter
                if 0 <= x < edges2.shape[1] and 0 <= y < edges2.shape[0]:
                    baseline_pts.append((x, y))
        print(f"[frame {frame_idx}] baseline intersections kept: {len(baseline_pts)}")
        baseline_viz = cv2.cvtColor(edges2, cv2.COLOR_GRAY2BGR)
        for x, y in baseline_pts:
            cv2.circle(baseline_viz, (int(round(x)), int(round(y))), 7, (0, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        masked_baseline_intersections_writer.write(baseline_viz)

        if masked_clusters_writer is not None:
            cluster_viz2 = np.zeros((edges2.shape[0], edges2.shape[1], 3), dtype=np.uint8)
            masked_clusters_writer.write(cluster_viz2)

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
    masked_writer.release()
    masked_lines_writer.release()
    masked_clusters_writer.release()
    lines_candidates_writer.release()
    masked_lines_candidates_writer.release()
    masked_lines_primary_writer.release()
    masked_lines_primary_supp_writer.release()
    masked_baseline_intersections_writer.release()
    masked_corners_writer.release()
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
        sobel_ksize=args.sobel_ksize,
        max_ori_bins_taken=args.max_ori_bins_taken,
        min_line_coverage=args.min_line_coverage,
        max_lines_in_cluster=args.max_lines_in_cluster,
        cluster_suppress_angle=math.radians(args.cluster_suppress_angle_deg),
        cluster_suppress_dist=args.cluster_suppress_dist,
        clip_bottom_pixels=args.clip_bottom_pixels,
        primary_line_shift=args.primary_line_shift,
        mask_boundary_trim=args.mask_boundary_trim,
        baseline_intersection_dist=args.baseline_intersection_dist,
        save_videos=args.save_videos,
        debug_clusters_output=args.debug_clusters_output,
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
