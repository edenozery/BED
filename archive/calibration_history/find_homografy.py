#!/usr/bin/env python3
"""
Find homography from frame baseline intersections to a template baseline and
project masked edges onto the template plane.

Steps:
1) Extract baseline intersection points from the masked pipeline (uses primary lines).
2) Define 4 points on the template baseline (placeholder; fill with real coords).
3) Enumerate point pairings between frame keypoints and template keypoints.
4) For each pairing, compute homography with cv2.findHomography(..., RANSAC).
5) Keep the best H by lowest reprojection error; warp masked edges to template and color red.

Note: You MUST fill in template_points_baseline below with the actual baseline keypoints
from your court template.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

import line_edge_detector as led
from generate_court_template import (
    get_right_baseline_keypoints,
    COURT_LEN_FT,
    COURT_WID_FT,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", type=Path, required=True, help="Input video")
    p.add_argument("--template", "-t", type=Path, required=True, help="Template image (court)")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output projected video")
    p.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    p.add_argument("--primary-line-shift", type=float, default=20.0)
    p.add_argument("--baseline-intersection-dist", type=float, default=5.0)
    p.add_argument("--cluster-suppress-angle-deg", type=float, default=8.0)
    p.add_argument("--cluster-suppress-dist", type=float, default=15.0)
    p.add_argument("--min-line-length", type=int, default=200)
    p.add_argument("--max-line-gap", type=int, default=80)
    p.add_argument("--hough-threshold", type=int, default=40)
    p.add_argument("--max-lines", type=int, default=350)
    p.add_argument("--min-line-coverage", type=float, default=0.6)
    p.add_argument("--mask-boundary-trim", type=int, default=10)
    p.add_argument("--sobel-ksize", type=int, default=17)
    p.add_argument("--canny", nargs=2, type=float, default=(40, 120))
    p.add_argument("--blur", type=int, default=3)
    p.add_argument("--dilate", type=int, default=3)
    return p.parse_args()


def choose_best_h(frame_pts: List[Tuple[float, float]], tmpl_pts: np.ndarray) -> Optional[np.ndarray]:
    if len(frame_pts) < 4 or tmpl_pts.shape[0] < 4:
        return None
    frame_pts_arr = np.array(frame_pts, dtype=np.float32)
    best_H = None
    best_err = 1e18
    for comb in itertools.combinations(range(len(frame_pts_arr)), 4):
        src = frame_pts_arr[list(comb)]
        dst = tmpl_pts[:4]  # use first 4 template baseline points (assumed ordered)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None or mask is None:
            continue
        proj = cv2.perspectiveTransform(src[None, :, :], H)[0]
        err = np.linalg.norm(proj - dst, axis=1).mean()
        if err < best_err:
            best_err = err
            best_H = H
    return best_H


def template_bbox_mask(img: np.ndarray) -> Tuple[int, int, int, int]:
    """Return bbox (x_min, y_min, x_max, y_max) of non-white pixels."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray < 250  # not white
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        return 0, 0, img.shape[1] - 1, img.shape[0] - 1
    return xs.min(), ys.min(), xs.max(), ys.max()


def court_to_img_bbox(points_ft: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """Map court feet coords to image pixels using detected bbox (no padding assumption)."""
    x_min, y_min, x_max, y_max = bbox
    w = x_max - x_min
    h = y_max - y_min
    pts = points_ft.astype(np.float32)
    x_img = x_min + (pts[:, 0] / COURT_LEN_FT) * w
    y_img = y_min + (1.0 - (pts[:, 1] / COURT_WID_FT)) * h  # flip y
    return np.stack([x_img, y_img], axis=1)


def main():
    args = parse_args()
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.input}")

    tmpl = cv2.imread(str(args.template), cv2.IMREAD_COLOR)
    if tmpl is None:
        raise FileNotFoundError(f"Could not read template image: {args.template}")
    Ht, Wt = tmpl.shape[:2]

    tmpl_bbox = template_bbox_mask(tmpl)
    pts_ft = np.array(get_right_baseline_keypoints(), dtype=np.float32)
    template_points_baseline = court_to_img_bbox(pts_ft, tmpl_bbox)

    # Draw template keypoints preview
    tmpl_preview = tmpl.copy()
    for (x, y) in template_points_baseline:
        cv2.circle(tmpl_preview, (int(round(x)), int(round(y))), 6, (0, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
    preview_path = args.output.with_stem(args.output.stem + "_template_kps").with_suffix(".png")
    cv2.imwrite(str(preview_path), tmpl_preview)

    out = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                          cap.get(cv2.CAP_PROP_FPS), (Wt, Ht))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open writer: {args.output}")

    # Keypoints overlay on original input frames
    overlay_path = args.output.with_stem(args.output.stem + "_baseline_kps")
    overlay_writer = cv2.VideoWriter(str(overlay_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                     cap.get(cv2.CAP_PROP_FPS),
                                     (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    if not overlay_writer.isOpened():
        cap.release()
        out.release()
        raise RuntimeError(f"Could not open writer: {overlay_path}")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if args.max_frames and frame_idx > args.max_frames:
            break

        # Extract baseline intersections
        baseline_pts = led.find_baseline_intersections_single_frame(
            frame,
            canny_low=args.canny[0],
            canny_high=args.canny[1],
            blur=args.blur,
            dilate=args.dilate,
            sobel_ksize=args.sobel_ksize,
            min_line_length=args.min_line_length,
            max_line_gap=args.max_line_gap,
            hough_thresh=args.hough_threshold,
            max_lines=args.max_lines,
            min_line_coverage=args.min_line_coverage,
            cluster_suppress_angle_deg=args.cluster_suppress_angle_deg,
            cluster_suppress_dist=args.cluster_suppress_dist,
            primary_angle_tol_deg=args.cluster_suppress_angle_deg,
            mask_boundary_trim=args.mask_boundary_trim,
            primary_line_shift=args.primary_line_shift,
            baseline_intersection_dist=args.baseline_intersection_dist,
        )
        print(f"[frame {frame_idx}] baseline_pts: {len(baseline_pts)}", flush=True)

        # draw keypoints on original frame
        overlay_frame = frame.copy()
        for (x, y) in baseline_pts:
            cv2.circle(overlay_frame, (int(round(x)), int(round(y))), 6, (0, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        overlay_writer.write(overlay_frame)

        if len(template_points_baseline) < 4 or len(baseline_pts) < 4:
            print(f"[frame {frame_idx}] skip homography (template_pts={len(template_points_baseline)}, frame_pts={len(baseline_pts)})", flush=True)
            out.write(tmpl.copy())
            continue

        H = choose_best_h(baseline_pts, template_points_baseline)
        if H is None:
            print(f"[frame {frame_idx}] homography not found (degenerate points)", flush=True)
            out.write(tmpl.copy())
            continue

        # Build masked edges (reuse helper logic)
        gray, edges = led.preprocess_gray_and_edges(
            frame, blur=args.blur, t_low=args.canny[0], t_high=args.canny[1]
        )
        if args.dilate and args.dilate > 0:
            k = args.dilate | 1
            edges = cv2.dilate(edges, np.ones((k, k), np.uint8), iterations=1)

        # Simple mask: we reuse edges directly; for better fidelity, integrate full masking if needed.
        warped = cv2.warpPerspective(edges, H, (Wt, Ht))
        warped_color = np.zeros_like(tmpl)
        warped_color[warped > 0] = (0, 0, 255)  # red
        composed = tmpl.copy()
        mask = warped > 0
        composed[mask] = warped_color[mask]

        # Project and draw frame keypoints onto template
        pts_frame = np.array(baseline_pts, dtype=np.float32)
        proj_pts = cv2.perspectiveTransform(pts_frame[None, :, :], H)[0]
        print(f"[frame {frame_idx}] projected points: {len(proj_pts)}", flush=True)
        for (x, y) in proj_pts:
            cv2.circle(composed, (int(round(x)), int(round(y))), 7, (255, 0, 255), thickness=-1, lineType=cv2.LINE_AA)

        out.write(composed)

    cap.release()
    out.release()
    overlay_writer.release()


if __name__ == "__main__":
    main()
