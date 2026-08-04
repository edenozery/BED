#!/usr/bin/env python3
"""
Find homography from manually selected keypoints on a frame and template.

Steps:
1) Display first frame from input video and let user click keypoints.
2) Display template image and let user click corresponding keypoints (same order).
3) Match keypoints by order (1st frame point -> 1st template point).
4) Compute homography with cv2.findHomography.
5) Project frame keypoints to template and save annotated images.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", type=Path, required=True, help="Input video")
    p.add_argument("--template", "-t", type=Path, required=True, help="Template image (court)")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output directory for annotated images")
    return p.parse_args()


# Global variables for mouse callback
clicked_points: List[Tuple[int, int]] = []
current_image: Optional[np.ndarray] = None
window_name: str = ""


def mouse_callback(event, x, y, flags, param):
    """Mouse callback to collect clicked points."""
    global clicked_points, current_image
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        # Draw the point on the image
        cv2.circle(current_image, (x, y), 6, (0, 255, 0), thickness=-1, lineType=cv2.LINE_AA)
        # Draw point number
        cv2.putText(current_image, str(len(clicked_points)), (x + 10, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(window_name, current_image)
        print(f"Point {len(clicked_points)}: ({x}, {y})")


def collect_points_interactive(image: np.ndarray, title: str) -> List[Tuple[int, int]]:
    """Display image and let user click points. Press 'q' to finish."""
    global clicked_points, current_image, window_name
    clicked_points = []
    current_image = image.copy()
    window_name = title
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print(f"\n=== {title} ===")
    print("Click points in order. Press 'q' when done.")
    print("Press 'r' to reset all points.")
    
    while True:
        cv2.imshow(window_name, current_image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            clicked_points = []
            current_image = image.copy()
            print("Points reset. Click again.")
    
    cv2.destroyWindow(window_name)
    return clicked_points.copy()


def main():
    args = parse_args()
    
    # Ensure output directory exists
    args.output.mkdir(parents=True, exist_ok=True)
    
    # Read first frame from video
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.input}")
    
    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Could not read first frame from video: {args.input}")
    cap.release()
    
    # Read template image
    tmpl = cv2.imread(str(args.template), cv2.IMREAD_COLOR)
    if tmpl is None:
        raise FileNotFoundError(f"Could not read template image: {args.template}")
    
    # Collect keypoints from first frame
    print("\n" + "="*60)
    print("STEP 1: Click keypoints on the FIRST FRAME")
    print("="*60)
    frame_points = collect_points_interactive(first_frame, "First Frame - Click Keypoints")
    
    if len(frame_points) < 4:
        raise ValueError(f"Need at least 4 points, got {len(frame_points)}")
    
    print(f"\nCollected {len(frame_points)} points from frame:")
    for i, (x, y) in enumerate(frame_points, 1):
        print(f"  Point {i}: ({x}, {y})")
    
    # Collect corresponding keypoints from template
    print("\n" + "="*60)
    print("STEP 2: Click keypoints on the TEMPLATE (same order as frame)")
    print("="*60)
    print(f"Please click {len(frame_points)} points in the same order as the frame.")
    template_points = collect_points_interactive(tmpl, "Template - Click Keypoints")
    
    if len(template_points) != len(frame_points):
        raise ValueError(f"Template points ({len(template_points)}) must match frame points ({len(frame_points)})")
    
    print(f"\nCollected {len(template_points)} points from template:")
    for i, (x, y) in enumerate(template_points, 1):
        print(f"  Point {i}: ({x}, {y})")
    
    # Convert to numpy arrays for homography computation
    frame_pts_arr = np.array(frame_points, dtype=np.float32)
    template_pts_arr = np.array(template_points, dtype=np.float32)
    
    # Compute homography
    print("\nComputing homography...")
    H, mask = cv2.findHomography(frame_pts_arr, template_pts_arr, cv2.RANSAC, 5.0)
    if H is None:
        raise RuntimeError("Failed to compute homography")
    
    print("Homography computed successfully!")
    print("\nHomography matrix (3x3):")
    print("=" * 50)
    for i, row in enumerate(H):
        print(f"  [{row[0]:12.6f}  {row[1]:12.6f}  {row[2]:12.6f}]")
    print("=" * 50)
    
    # Save homography matrix to file
    homography_file = args.output / "homography_matrix.txt"
    with open(homography_file, 'w') as f:
        f.write("Homography Matrix (3x3)\n")
        f.write("=" * 50 + "\n")
        for i, row in enumerate(H):
            f.write(f"[{row[0]:12.6f}  {row[1]:12.6f}  {row[2]:12.6f}]\n")
        f.write("=" * 50 + "\n")
        f.write("\nAs numpy array:\n")
        f.write(f"{H}\n")
    print(f"\nHomography matrix saved to: {homography_file}")
    
    # Project frame points to template
    proj_pts = cv2.perspectiveTransform(frame_pts_arr[None, :, :], H)[0]
    print(f"\nProjected {len(proj_pts)} points from frame to template:")
    for i, (x, y) in enumerate(proj_pts, 1):
        print(f"  Point {i}: ({x:.2f}, {y:.2f})")
    
    # Create annotated images
    # 1. Frame with keypoints
    frame_annotated = first_frame.copy()
    for i, (x, y) in enumerate(frame_points, 1):
        cv2.circle(frame_annotated, (x, y), 8, (0, 255, 0), thickness=-1, lineType=cv2.LINE_AA)
        cv2.putText(frame_annotated, str(i), (x + 12, y - 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    
    # 2. Template with keypoints
    template_annotated = tmpl.copy()
    for i, (x, y) in enumerate(template_points, 1):
        cv2.circle(template_annotated, (x, y), 8, (0, 255, 0), thickness=-1, lineType=cv2.LINE_AA)
        cv2.putText(template_annotated, str(i), (x + 12, y - 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    
    # 3. Template with projected points
    template_projected = tmpl.copy()
    for i, (x, y) in enumerate(proj_pts, 1):
        x_int, y_int = int(round(x)), int(round(y))
        cv2.circle(template_projected, (x_int, y_int), 8, (255, 0, 255), thickness=-1, lineType=cv2.LINE_AA)
        cv2.putText(template_projected, str(i), (x_int + 12, y_int - 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA)
    
    # Save annotated images
    frame_output_path = args.output / "manual_keypoints_frame.png"
    template_output_path = args.output / "manual_keypoints_template.png"
    projected_output_path = args.output / "projected_points_template.png"
    
    cv2.imwrite(str(frame_output_path), frame_annotated)
    cv2.imwrite(str(template_output_path), template_annotated)
    cv2.imwrite(str(projected_output_path), template_projected)
    
    print(f"\nSaved annotated images:")
    print(f"  Frame keypoints: {frame_output_path}")
    print(f"  Template keypoints: {template_output_path}")
    print(f"  Projected points: {projected_output_path}")
    
    # Project entire frame pixels to template
    print("\nProjecting frame pixels to template...")
    Ht, Wt = tmpl.shape[:2]
    warped_frame = cv2.warpPerspective(first_frame, H, (Wt, Ht))
    
    # Create composite: template with warped frame overlaid (with transparency)
    # Use alpha blending: composite = template * (1-alpha) + warped_frame * alpha
    # Only blend where warped_frame has valid pixels (not black/zero)
    composite = tmpl.copy().astype(np.float32)
    warped_float = warped_frame.astype(np.float32)
    
    # Create mask for valid pixels in warped frame (non-zero pixels)
    mask = np.any(warped_frame > 0, axis=2).astype(np.float32)
    alpha = 0.6  # 60% warped frame, 40% template
    
    # Blend: where mask is 1, use alpha blending; where mask is 0, keep template
    for c in range(3):
        composite[:, :, c] = composite[:, :, c] * (1 - mask * alpha) + warped_float[:, :, c] * (mask * alpha)
    
    composite = composite.astype(np.uint8)
    
    # Save projected images
    warped_output_path = args.output / "projected_frame.png"
    composite_output_path = args.output / "projected_frame_composite.png"
    
    cv2.imwrite(str(warped_output_path), warped_frame)
    cv2.imwrite(str(composite_output_path), composite)
    
    print(f"Saved projected images:")
    print(f"  Warped frame: {warped_output_path}")
    print(f"  Composite (template + warped frame): {composite_output_path}")
    
    # Print reprojection error
    errors = np.linalg.norm(proj_pts - template_pts_arr, axis=1)
    print(f"\nReprojection errors per point:")
    for i, err in enumerate(errors, 1):
        print(f"  Point {i}: {err:.2f} pixels")
    print(f"Mean reprojection error: {errors.mean():.2f} pixels")


if __name__ == "__main__":
    main()
