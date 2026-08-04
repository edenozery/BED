"""Shared bbox/IoU/crop helpers used across detection, tracking, and possession modules.

Consolidates logic that was reimplemented slightly differently in half a dozen places
in the original prototype (crop_ball / crop_around_ball / ball_is_inside_player, etc.).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

BBox = Tuple[float, float, float, float]  # x1, y1, x2, y2


def iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def center(box: BBox) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def contains_point(box: BBox, point: Tuple[float, float]) -> bool:
    x1, y1, x2, y2 = box
    px, py = point
    return x1 <= px <= x2 and y1 <= py <= y2


def distance(point_a: Tuple[float, float], point_b: Tuple[float, float]) -> float:
    return float(np.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1]))


def crop_square(frame: np.ndarray, box: BBox, out_size: int, context: float = 1.0) -> np.ndarray:
    """Crop a context-padded square region around `box` from `frame`, resized to `out_size`.

    `context` scales the crop side length relative to the box's own size (1.0 = crop
    side equals max(box_w, box_h); >1.0 pads outward). Several `--context`-style flags
    in the original prototype were silently ignored (hardcoded crop size regardless of
    the flag's value) -- this is the one implementation where `context` actually does
    something, and it's used by every caller instead of being reimplemented per-script.
    """
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1, 1.0) * context
    half = side / 2.0

    left, top = int(round(cx - half)), int(round(cy - half))
    right, bottom = int(round(cx + half)), int(round(cy + half))

    left_pad, top_pad = max(0, -left), max(0, -top)
    right_pad, bottom_pad = max(0, right - w), max(0, bottom - h)
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)

    crop = frame[top:bottom, left:right]
    if left_pad or top_pad or right_pad or bottom_pad:
        crop = cv2.copyMakeBorder(
            crop, top_pad, bottom_pad, left_pad, right_pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    return cv2.resize(crop, (out_size, out_size))
