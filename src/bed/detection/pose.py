"""YOLOv8-pose human keypoint detection.

Ported from the pose handling in `bed_pose_pipeline/pipeline_players.py` (whose
`download_pose_model.py` did nothing but warm the ultralytics cache for
`yolov8n-pose.pt`). Used by `bed.possession.pose_based`, which decides possession
from wrist position rather than bounding-box overlap.

Keypoints follow the COCO 17-point convention; the indices this project cares about
are exposed as named constants rather than the bare `9`/`10` the prototype used
inline.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from bed.common.config import get_settings, resolve_device
from bed.common.detections import Detection
from bed.common.geometry import crop_square

# COCO 17-keypoint layout
NOSE = 0
LEFT_WRIST, RIGHT_WRIST = 9, 10
WRIST_INDICES = (LEFT_WRIST, RIGHT_WRIST)
NUM_KEYPOINTS = 17

DEFAULT_KEYPOINT_CONF = 0.25

#: 0-based COCO skeleton, for drawing
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),            # face
    (5, 6), (5, 11), (6, 12), (11, 12),        # torso
    (5, 7), (7, 9), (6, 8), (8, 10),           # arms
    (11, 13), (13, 15), (12, 14), (14, 16),    # legs
]


class PoseDetector:
    """Wraps a YOLO pose model, returning (17, 3) `[x, y, conf]` keypoint arrays."""

    def __init__(self, weights: str = "yolov8n-pose.pt", device: Optional[str] = None, conf: float = 0.25):
        from ultralytics import YOLO

        # ultralytics resolves a bare name from its cache / downloads it; prefer a
        # copy sitting in the project root if one is already there.
        local = get_settings().paths.project_root / weights
        self.device = resolve_device(device)
        self.model = YOLO(str(local) if local.exists() else weights)
        try:
            self.model.to(self.device)
        except Exception:
            pass
        self.conf = conf

    def detect_on_crop(self, crop: np.ndarray, offset_x: int, offset_y: int) -> List[np.ndarray]:
        """Run pose on a crop; return keypoints translated back to frame coordinates."""
        results = self.model.predict(source=crop, conf=self.conf, device=self.device, verbose=False)
        out: List[np.ndarray] = []
        for r in results:
            if r.keypoints is None:
                continue
            data = r.keypoints.data.cpu().numpy()  # (N, 17, 3)
            for kpts in data:
                shifted = kpts.copy()
                shifted[:, 0] += offset_x
                shifted[:, 1] += offset_y
                out.append(shifted)
        return out

    def detect_for_players(
        self,
        frame: np.ndarray,
        players: List[Detection],
        near: Optional[Detection] = None,
        max_distance: float = 300.0,
        context: float = 1.5,
    ) -> List[Tuple[Detection, np.ndarray]]:
        """Pose for each player, cropped to their box.

        `near` (normally the ball) plus `max_distance` restricts the work to players
        plausibly involved in the play -- running pose on all ten players every frame
        is wasteful when only those close to the ball can be holding it. Passing
        `near=None` disables that filter and poses every player.

        Returns `(player_detection, keypoints)` pairs, at most one per player.
        """
        results: List[Tuple[Detection, np.ndarray]] = []
        for player in players:
            if near is not None:
                px, py = player.center
                bx, by = near.center
                if float(np.hypot(px - bx, py - by)) > max_distance:
                    continue

            side = max(player.x2 - player.x1, player.y2 - player.y1, 1.0) * context
            cx, cy = player.center
            offset_x, offset_y = int(round(cx - side / 2)), int(round(cy - side / 2))
            crop = crop_square(frame, player.bbox, out_size=int(round(side)), context=context)

            keypoints = self.detect_on_crop(crop, offset_x, offset_y)
            if keypoints:
                results.append((player, keypoints[0]))
        return results


def visible_keypoint(keypoints: np.ndarray, index: int, conf_threshold: float = DEFAULT_KEYPOINT_CONF):
    """Return `(x, y)` for a keypoint if it clears the confidence threshold, else None."""
    if index >= keypoints.shape[0]:
        return None
    x, y, conf = keypoints[index][:3]
    return (float(x), float(y)) if conf >= conf_threshold else None
