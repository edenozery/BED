"""Generic Ultralytics YOLO wrapper with tiled inference for high-resolution frames.

Ported from the original prototype's `basketball_tracking_linux/predict_video.py`,
which splits each frame into overlapping tiles, runs YOLO per tile, and merges results
with NMS -- necessary because a basketball is a very small object relative to a full
broadcast-resolution frame. Falls back to single-shot whole-frame inference when the
frame is smaller than one tile.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from bed.common.config import resolve_device
from bed.common.detections import Detection
from bed.common.geometry import iou


def get_tiles(frame_width: int, frame_height: int, tile_size: int, overlap: int) -> List[Tuple[int, int, int, int]]:
    """Compute (x1, y1, x2, y2) tile positions covering the full frame, including the
    trailing edge (last row/column is shifted inward rather than left with a gap)."""
    tiles: List[Tuple[int, int, int, int]] = []
    step = tile_size - overlap
    if step <= 0:
        step = tile_size

    y = 0
    while y < frame_height:
        x = 0
        while x < frame_width:
            x1, y1 = x, y
            x2, y2 = min(x + tile_size, frame_width), min(y + tile_size, frame_height)
            tiles.append((x1, y1, x2, y2))
            if x + tile_size >= frame_width:
                break
            x += step
            if x + tile_size > frame_width:
                x = max(0, frame_width - tile_size)
                if x == x1:
                    break
        if y + tile_size >= frame_height:
            break
        y += step
        if y + tile_size > frame_height:
            y = max(0, frame_height - tile_size)
    return tiles


def non_max_suppression(detections: List[Detection], iou_threshold: float) -> List[Detection]:
    """Greedy per-class NMS, highest confidence first."""
    remaining = sorted(detections, key=lambda d: d.conf, reverse=True)
    kept: List[Detection] = []
    while remaining:
        best = remaining.pop(0)
        kept.append(best)
        remaining = [d for d in remaining if d.cls != best.cls or iou(best.bbox, d.bbox) < iou_threshold]
    return kept


class TiledYoloDetector:
    """Runs a YOLO model over tiled crops of each frame and merges results with NMS."""

    def __init__(
        self,
        weights: str,
        device: Optional[str] = None,
        tile_size: int = 640,
        overlap: int = 100,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.5,
        tiled: bool = True,
    ):
        from ultralytics import YOLO

        self.device = resolve_device(device)
        self.model = YOLO(str(weights))
        try:
            self.model.to(self.device)
        except Exception:
            pass  # some backends fail to transfer certain ops (e.g. MPS); fall back silently
        self.tile_size = tile_size
        self.overlap = overlap
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.tiled = tiled

    def _predict_tile(self, tile: np.ndarray, offset_x: int, offset_y: int, frame_idx: int) -> List[Detection]:
        results = self.model(tile, conf=self.conf_threshold, verbose=False)[0]
        detections: List[Detection] = []
        if results.boxes is None:
            return detections
        boxes = results.boxes
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
            detections.append(
                Detection(
                    frame=frame_idx,
                    cls=int(boxes.cls[i].item()),
                    x1=float(x1) + offset_x,
                    y1=float(y1) + offset_y,
                    x2=float(x2) + offset_x,
                    y2=float(y2) + offset_y,
                    conf=float(boxes.conf[i].item()),
                )
            )
        return detections

    def detect(self, frame: np.ndarray, frame_idx: int = 0) -> List[Detection]:
        frame_h, frame_w = frame.shape[:2]

        if not self.tiled:
            # Single whole-frame pass. Ultralytics letterboxes internally, so no
            # manual padding is needed -- and padding a 1280x720 frame up to a large
            # tile_size to force this branch would be far slower than tiling, not
            # faster. Appropriate when the target object is large relative to the
            # frame (a rim, or a ball in an already-cropped training clip).
            return non_max_suppression(
                self._predict_tile(frame, 0, 0, frame_idx), self.nms_threshold
            )

        if frame_w <= self.tile_size and frame_h <= self.tile_size:
            padded = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
            padded[:frame_h, :frame_w] = frame
            detections = [
                d for d in self._predict_tile(padded, 0, 0, frame_idx) if d.x1 < frame_w and d.y1 < frame_h
            ]
            for d in detections:
                d.x1, d.x2 = max(0.0, min(d.x1, frame_w)), max(0.0, min(d.x2, frame_w))
                d.y1, d.y2 = max(0.0, min(d.y1, frame_h)), max(0.0, min(d.y2, frame_h))
            return non_max_suppression(detections, self.nms_threshold)

        all_detections: List[Detection] = []
        for x1, y1, x2, y2 in get_tiles(frame_w, frame_h, self.tile_size, self.overlap):
            tile = frame[y1:y2, x1:x2]
            tile_h, tile_w = tile.shape[:2]
            if tile_w < self.tile_size or tile_h < self.tile_size:
                padded = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
                padded[:tile_h, :tile_w] = tile
                tile = padded
            all_detections.extend(self._predict_tile(tile, x1, y1, frame_idx))
        return non_max_suppression(all_detections, self.nms_threshold)
