#!/usr/bin/env python3
"""
Simple YOLO-based player/ball pipeline with optional precomputed detections.

Inputs:
- model path + video path (default: run YOLO + tracker for players/balls)
- OR optional txt logs: --input-player-detections and/or --input-ball-detections
  (format matches this script’s output: frame:class,x1,y1,x2,y2,conf;...)

Outputs:
- Annotated video with player (green) and ball (red) boxes (MP4)
- TXT file with per-frame PLAYER detections in the same format
"""

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

try:
    from segment_anything import sam_model_registry, SamPredictor  # type: ignore
except Exception:
    sam_model_registry = None
    SamPredictor = None

try:
    from bed_pose_pipeline.samurai_player_tracker import track_possessor_with_samurai
except ImportError:
    track_possessor_with_samurai = None  # type: ignore

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and track players with YOLO.")
    parser.add_argument("--model", required=True, type=Path, help="Path to YOLO weights (.pt).")
    parser.add_argument("--video", required=True, type=Path, help="Path to input video.")
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Path to save annotated video (default: alongside video with _players.mp4 suffix).",
    )
    parser.add_argument(
        "--output-txt",
        type=Path,
        default=None,
        help="Path to save detections txt (default: alongside video with _players.txt suffix).",
    )
    parser.add_argument(
        "--input-player-detections",
        type=Path,
        default=None,
        help="Optional player detections txt to skip running the model.",
    )
    parser.add_argument(
        "--input-ball-detections",
        type=Path,
        default=None,
        help="Optional ball detections txt to render balls in the output video.",
    )
    parser.add_argument(
        "--ball-conditioned-players",
        action="store_true",
        help="Detect players only inside a crop around the ball (uses ball detections per frame).",
    )
    parser.add_argument(
        "--ball-crop-size",
        type=int,
        default=400,
        help="Square crop size (pixels) around ball center when ball-conditioned player detection is enabled.",
    )
    parser.add_argument(
        "--possession-window",
        type=float,
        default=0.2,
        help="Seconds hand must be near ball to mark possession (pose-based).",
    )
    parser.add_argument(
        "--possession-lost-window",
        type=float,
        default=0.5,
        help="Seconds with hand not near ball to clear possession (pose-based).",
    )
    parser.add_argument(
        "--pose-model",
        type=str,
        default="yolov8n-pose.pt",
        help="Path or name of YOLOv8 pose model (e.g. yolov8n-pose.pt). Auto-downloads if not found.",
    )
    parser.add_argument(
        "--hand-ball-distance",
        type=float,
        default=50.0,
        help="Max pixel distance from wrist to ball center to consider hand-on-ball (pose-based possession).",
    )
    parser.add_argument(
        "--draw-pose-keypoints",
        action="store_true",
        default=True,
        help="Draw detected pose keypoints/skeleton on output video (default: True).",
    )
    parser.add_argument(
        "--no-draw-pose-keypoints",
        action="store_false",
        dest="draw_pose_keypoints",
        help="Disable drawing pose keypoints on output video.",
    )
    parser.add_argument(
        "--track-iou-threshold",
        type=float,
        default=0.1,
        help="IoU threshold for linking ball-containing player boxes across frames.",
    )
    parser.add_argument(
        "--segment-players",
        action="store_true",
        help="Enable SAM-based segmentation for player boxes (paints player pixels blue).",
    )
    parser.add_argument(
        "--sam-model",
        type=str,
        default="vit_h",
        choices=["vit_h", "vit_l", "vit_b"],
        help="SAM backbone to use when segmenting players (default: vit_h).",
    )
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        default=None,
        help="Path to SAM checkpoint (e.g., sam_vit_h_4b8939.pth). Required when --segment-players is set.",
    )
    parser.add_argument("--device", default="auto", help='Device string for Ultralytics (e.g., "cpu", "cuda:0", "mps").')
    parser.add_argument("--conf", type=float, default=0.2, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="IOU threshold for NMS.")
    parser.add_argument(
        "--tracker",
        type=str,
        default="botsort.yaml",
        help="Tracker config for YOLO.track (e.g., botsort.yaml or bytetrack.yaml).",
    )
    parser.add_argument(
        "--samurai-model-path",
        type=Path,
        required=True,
        help="Path to SAM 2.1 checkpoint for SAMURAI (e.g. sam2.1_hiera_tiny.pt).",
    )
    parser.add_argument(
        "--samurai-mask-color",
        type=int,
        nargs=3,
        default=[255, 0, 0],
        metavar=("B", "G", "R"),
        help="BGR color for possessor mask overlay (default: 255 0 0 = blue).",
    )
    parser.add_argument(
        "--samurai-mask-alpha",
        type=float,
        default=0.5,
        help="Opacity of possessor mask overlay 0-1 (default: 0.5).",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def ensure_output_paths(video_path: Path, output_video: Optional[Path], output_txt: Optional[Path]) -> tuple[Path, Path]:
    stem = video_path.stem
    base_dir = video_path.parent
    out_video = output_video or base_dir / f"{stem}_players.mp4"
    out_txt = output_txt or base_dir / f"{stem}_players.txt"
    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    return out_video, out_txt


def get_player_class_ids(names: Dict[int, str]) -> List[int]:
    player_ids = [idx for idx, name in names.items() if "player" in name.lower()]
    if not player_ids:
        raise RuntimeError("No class containing 'player' found in model.names")
    return player_ids


def get_ball_class_ids(names: Dict[int, str]) -> List[int]:
    ball_ids = [idx for idx, name in names.items() if "ball" in name.lower()]
    return ball_ids


def write_detection_line(fh, frame_idx: int, dets: List[str]) -> None:
    if dets:
        fh.write(f"{frame_idx}:{';'.join(dets)}\n")
    else:
        fh.write(f"{frame_idx}:\n")


def annotate_frame(
    img,
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    ball_boxes: List[Tuple[str, int, int, int, int, float]],
    possession_box: Optional[Tuple[str, int, int, int, int, float]] = None,
    pose_results: Optional[List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]]] = None,
    draw_pose_keypoints: bool = False,
):
    annotated = img.copy()

    if draw_pose_keypoints and pose_results:
        _render_pose_keypoints(annotated, pose_results)

    def _draw(boxes, color):
        for name, x1, y1, x2, y2, conf in boxes:
            label = f"{name} {conf:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

    _draw(ball_boxes, (0, 0, 255))  # red for ball
    for pb in player_boxes:
        color = (0, 0, 255) if possession_box is not None and pb == possession_box else (0, 255, 0)
        _draw([pb], color)
    return annotated


def _extract_video_segment(
    video_path: Path,
    start_frame: int,
    end_frame: int,
    output_path: Path,
) -> None:
    """Extract frames [start_frame, end_frame] to a new video file."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for _ in range(end_frame - start_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)
    cap.release()
    writer.release()


def _apply_possessor_mask(
    frame_bgr: np.ndarray,
    mask: Optional[np.ndarray],
    color_bgr: Tuple[int, int, int],
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay possessor mask on frame. Returns copy if mask is valid, else original."""
    if mask is None or not mask.any():
        return frame_bgr
    out = frame_bgr.copy()
    mask_img = np.zeros((*mask.shape, 3), dtype=np.uint8)
    mask_img[mask] = color_bgr
    out = cv2.addWeighted(out, 1.0, mask_img, alpha, 0)
    return out


def _run_samurai_for_segments(
    video_path: Path,
    segments: List[Tuple[int, int, Tuple[int, int, int, int]]],
    model_path: Path,
    device: str,
) -> Dict[int, Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]]:
    """
    Run SAMURAI for each possession segment. Returns frame_idx -> (mask, bbox).
    """
    if track_possessor_with_samurai is None:
        raise ImportError("SAMURAI tracker not available. See INSTALL_SAMURAI.md.")
    sam_device = device
    if device == "auto":
        if torch.cuda.is_available():
            sam_device = "cuda:0"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            sam_device = "mps"
        else:
            sam_device = "cpu"
    result: Dict[int, Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]] = {}
    for start_frame, end_frame, init_bbox in segments:
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                clip_path = Path(tmp.name)
            try:
                _extract_video_segment(video_path, start_frame, end_frame, clip_path)
                for clip_frame_idx, mask, bbox in track_possessor_with_samurai(
                    video_path=clip_path,
                    init_frame_idx=0,
                    init_bbox=init_bbox,
                    model_path=str(model_path),
                    device=sam_device,
                ):
                    orig_frame_idx = start_frame + clip_frame_idx
                    if orig_frame_idx > end_frame:
                        break
                    result[orig_frame_idx] = (mask, bbox)
            finally:
                clip_path.unlink(missing_ok=True)
        except Exception as e:
            logging.warning(
                "SAMURAI failed for segment %s-%s: %s: %s",
                start_frame, end_frame, type(e).__name__, e, exc_info=True,
            )
    return result


def parse_detection_log(path: Path) -> Dict[int, List[Tuple[str, int, int, int, int, float]]]:
    """
    Parse a detection txt in format:
      frame:class,x1,y1,x2,y2,conf;class,...
    Returns dict of frame -> list of (name, x1,y1,x2,y2,conf)
    """
    out: Dict[int, List[Tuple[str, int, int, int, int, float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            frame_str, rest = line.split(":", 1)
            try:
                frame_idx = int(frame_str)
            except ValueError:
                continue
            entries = []
            for det_str in rest.split(";"):
                det_str = det_str.strip()
                if not det_str:
                    continue
                parts = det_str.split(",")
                if len(parts) < 6:
                    continue
                name = parts[0].strip()
                try:
                    x1 = int(float(parts[1])); y1 = int(float(parts[2]))
                    x2 = int(float(parts[3])); y2 = int(float(parts[4]))
                    conf = float(parts[5])
                except ValueError:
                    continue
                entries.append((name, x1, y1, x2, y2, conf))
            out[frame_idx] = entries
    return out


def load_sam_predictor(checkpoint: Path, device: str, model_name: str):
    if SamPredictor is None or sam_model_registry is None:
        raise ImportError("segment-anything is not installed. Install with `pip install git+https://github.com/facebookresearch/segment-anything.git`.")
    if model_name not in sam_model_registry:
        raise ValueError(f"Unsupported SAM model '{model_name}'. Choose from {list(sam_model_registry.keys())}.")
    model = sam_model_registry[model_name](checkpoint=str(checkpoint))
    model.to(device=device)
    return SamPredictor(model)


def apply_player_segmentation(
    frame_bgr: np.ndarray,
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    predictor: Optional["SamPredictor"],
) -> np.ndarray:
    """Color player pixels blue using SAM masks."""
    if predictor is None or not player_boxes:
        return frame_bgr

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(frame_rgb)
    out = frame_bgr.copy()

    for _, x1, y1, x2, y2, _ in player_boxes:
        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        try:
            masks, scores, _ = predictor.predict(box=box, multimask_output=True)
        except Exception:
            continue
        if masks is None or len(masks) == 0:
            continue
        mask = masks[np.argmax(scores)]
        out[mask] = (255, 0, 0)  # blue in BGR
    return out


def _point_to_rect_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance from point to axis-aligned rectangle (0 if inside)."""
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return float(np.hypot(dx, dy))


def select_closest_player_to_ball(
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    ball_boxes: List[Tuple[str, int, int, int, int, float]],
) -> Optional[Tuple[str, int, int, int, int, float]]:
    """
    Pick the single player box whose center or boundary is closest to any ball center.
    Distance metric: min of (player-center distance, point-to-rect distance) to ball center.
    """
    if not player_boxes or not ball_boxes:
        return None

    best = None
    best_dist = float("inf")
    for b_name, bx1, by1, bx2, by2, _ in ball_boxes:
        bc_x = (bx1 + bx2) / 2.0
        bc_y = (by1 + by2) / 2.0
        for p in player_boxes:
            _, px1, py1, px2, py2, _ = p
            pc_x = (px1 + px2) / 2.0
            pc_y = (py1 + py2) / 2.0
            dist_center = float(np.hypot(pc_x - bc_x, pc_y - bc_y))
            dist_rect = _point_to_rect_distance(bc_x, bc_y, px1, py1, px2, py2)
            dist = min(dist_center, dist_rect)
            if dist < best_dist:
                best_dist = dist
                best = p
    return best


def crop_around_ball(frame: np.ndarray, ball_box: Tuple[str, int, int, int, int, float], crop_size: int):
    """Return crop and its top-left offset into the original frame."""
    h, w = frame.shape[:2]
    _, x1, y1, x2, y2, _ = ball_box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half = crop_size / 2.0
    left = int(max(0, cx - half))
    top = int(max(0, cy - half))
    right = int(min(w, left + crop_size))
    bottom = int(min(h, top + crop_size))
    # adjust if near border to keep size if possible
    if right - left < crop_size and right == w:
        left = max(0, w - crop_size)
    if bottom - top < crop_size and bottom == h:
        top = max(0, h - crop_size)
    crop = frame[top:bottom, left:right]
    return crop, left, top


def crop_around_box(frame: np.ndarray, box: Tuple[str, int, int, int, int, float], scale: float = 1.5):
    """Crop around a given bbox with some scale factor; returns crop and offset."""
    h, w = frame.shape[:2]
    _, x1, y1, x2, y2, _ = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = (x2 - x1) * scale
    bh = (y2 - y1) * scale
    half_w = bw / 2.0
    half_h = bh / 2.0
    left = int(max(0, cx - half_w))
    top = int(max(0, cy - half_h))
    right = int(min(w, cx + half_w))
    bottom = int(min(h, cy + half_h))
    crop = frame[top:bottom, left:right]
    return crop, left, top


def rounded_imgsz_for_crop(crop: np.ndarray, fallback: int = 256) -> int:
    """Return a stride-aligned square size (multiple of 32) based on crop dimensions."""
    side = max(crop.shape[0], crop.shape[1])
    target = max(fallback, ((side + 31) // 32) * 32)
    return int(target)


def center(bbox: Tuple[str, int, int, int, int, float]) -> Tuple[float, float]:
    _, x1, y1, x2, y2, _ = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def match_by_iou(prev_bbox: Optional[Tuple[str, int, int, int, int, float]], detections: List[Tuple[str, int, int, int, int, float]], iou_thresh: float) -> Optional[Tuple[str, int, int, int, int, float]]:
    if prev_bbox is None or not detections:
        return None
    best = None
    best_iou = -1.0
    for d in detections:
        i = box_iou(prev_bbox, d)
        if i > best_iou:
            best_iou = i
            best = d
    return best if best is not None and best_iou >= iou_thresh else None


def box_iou(a: Tuple[str, int, int, int, int, float], b: Tuple[str, int, int, int, int, float]) -> float:
    _, ax1, ay1, ax2, ay2, _ = a
    _, bx1, by1, bx2, by2, _ = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter + 1e-6
    return float(inter / denom) if denom > 0 else 0.0


# COCO keypoint indices: 9=left_wrist, 10=right_wrist
WRIST_KEYPOINT_INDICES = (9, 10)
KEYPOINT_CONF_THRESHOLD = 0.25

# COCO skeleton connections (0-based indices) for drawing
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # face
    (5, 6), (5, 11), (6, 12), (11, 12),  # torso
    (5, 7), (7, 9), (6, 8), (8, 10),  # arms
    (11, 13), (13, 15), (12, 14), (14, 16),  # legs
]


def _render_pose_keypoints(
    img: np.ndarray,
    pose_results: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]],
    kpt_radius: int = 4,
    skeleton_color: Tuple[int, int, int] = (0, 255, 255),
    kpt_color: Tuple[int, int, int] = (0, 255, 255),
) -> None:
    """Draw keypoints and skeleton on img in-place. Keypoints: (17, 3) [x, y, conf]."""
    for _, keypoints in pose_results:
        if keypoints.shape[0] < 17:
            continue
        kpts = keypoints[:, :3]
        for i, j in SKELETON_CONNECTIONS:
            if i >= len(kpts) or j >= len(kpts):
                continue
            x1, y1, c1 = kpts[i]
            x2, y2, c2 = kpts[j]
            if c1 >= KEYPOINT_CONF_THRESHOLD and c2 >= KEYPOINT_CONF_THRESHOLD:
                pt1 = (int(round(x1)), int(round(y1)))
                pt2 = (int(round(x2)), int(round(y2)))
                cv2.line(img, pt1, pt2, skeleton_color, 2, cv2.LINE_AA)
        for i in range(min(17, len(kpts))):
            x, y, c = kpts[i]
            if c >= KEYPOINT_CONF_THRESHOLD:
                center = (int(round(x)), int(round(y)))
                cv2.circle(img, center, kpt_radius, kpt_color, -1, cv2.LINE_AA)


def run_pose_on_crop(
    pose_model: YOLO,
    crop: np.ndarray,
    crop_offset_x: int,
    crop_offset_y: int,
    device: str,
) -> List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]]:
    """
    Run pose model on crop. Returns list of (player_bbox_frame, keypoints_frame)
    where keypoints_frame is (17, 3) array [x, y, conf] in frame coordinates.
    """
    results = pose_model.predict(
        source=crop,
        conf=0.1,
        device=device,
        verbose=False,
    )
    out: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]] = []
    for r in results:
        if r.keypoints is None or r.boxes is None:
            continue
        boxes = r.boxes
        keypoints = r.keypoints
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            bbox_frame = ("person", int(x1) + crop_offset_x, int(y1) + crop_offset_y,
                          int(x2) + crop_offset_x, int(y2) + crop_offset_y, float(boxes.conf[i]))
            kpt = keypoints.data[i]  # (17, 3) tensor
            if kpt is None or kpt.numel() == 0:
                continue
            kpt_np = kpt.cpu().numpy()
            kpt_frame = kpt_np.copy()
            kpt_frame[:, 0] += crop_offset_x
            kpt_frame[:, 1] += crop_offset_y
            out.append((bbox_frame, kpt_frame))
    return out


def run_pose_on_player_boxes(
    pose_model: YOLO,
    frame: np.ndarray,
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    ball_bbox: Optional[Tuple[str, int, int, int, int, float]],
    device: str,
    max_player_ball_dist: float = 300.0,
) -> List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]]:
    """
    Run pose on a crop around each player bbox. Only considers players near the ball.
    Returns list of (player_bbox, keypoints_frame) in frame coordinates.
    """
    if not player_boxes or ball_bbox is None:
        return []
    bc_x, bc_y = center(ball_bbox)
    out: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]] = []
    for pb in player_boxes:
        _, px1, py1, px2, py2, _ = pb
        pc_x = (px1 + px2) / 2.0
        pc_y = (py1 + py2) / 2.0
        dist = float(np.hypot(pc_x - bc_x, pc_y - bc_y))
        if dist > max_player_ball_dist:
            continue
        crop, off_x, off_y = crop_around_box(frame, pb, scale=1.5)
        if crop.size == 0:
            continue
        for bbox_frame, kpt_frame in run_pose_on_crop(pose_model, crop, off_x, off_y, device):
            out.append((pb, kpt_frame))
            break
    return out


def hand_near_ball(
    ball_bbox: Tuple[str, int, int, int, int, float],
    keypoints_frame: np.ndarray,
    max_distance: float,
    wrist_indices: Tuple[int, ...] = WRIST_KEYPOINT_INDICES,
) -> bool:
    """
    True if any wrist (visible) is within max_distance pixels of ball center.
    keypoints_frame: (17, 3) array [x, y, conf].
    """
    bc_x, bc_y = center(ball_bbox)
    for idx in wrist_indices:
        if idx >= keypoints_frame.shape[0]:
            continue
        x, y, conf = keypoints_frame[idx]
        if conf < KEYPOINT_CONF_THRESHOLD:
            continue
        dist = float(np.hypot(x - bc_x, y - bc_y))
        if dist <= max_distance:
            return True
    return False


def choose_player_with_hand_on_ball(
    ball_bbox: Tuple[str, int, int, int, int, float],
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    pose_results: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]],
    hand_ball_distance: float,
) -> Optional[Tuple[str, int, int, int, int, float]]:
    """
    Among players, pick the one whose hand (wrist) is nearest to the ball,
    if within hand_ball_distance. Match pose detections to player_boxes by IoU.
    """
    if not ball_bbox or not player_boxes or not pose_results:
        return None
    bc_x, bc_y = center(ball_bbox)
    best_player: Optional[Tuple[str, int, int, int, int, float]] = None
    best_dist = float("inf")
    for pose_bbox, keypoints in pose_results:
        if not hand_near_ball(ball_bbox, keypoints, hand_ball_distance):
            continue
        # match pose_bbox to a player_box by IoU
        matched_player = match_by_iou(pose_bbox, player_boxes, 0.1)
        if matched_player is None:
            continue
        # among wrist keypoints, find min distance to ball
        for idx in WRIST_KEYPOINT_INDICES:
            if idx >= keypoints.shape[0]:
                continue
            x, y, conf = keypoints[idx]
            if conf < KEYPOINT_CONF_THRESHOLD:
                continue
            dist = float(np.hypot(x - bc_x, y - bc_y))
            if dist < best_dist:
                best_dist = dist
                best_player = matched_player
    return best_player


def compute_possession_from_pose(
    ball_bbox: Optional[Tuple[str, int, int, int, int, float]],
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    pose_results: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]],
    pos_bbox: Optional[Tuple[str, int, int, int, int, float]],
    hand_ball_distance: float,
) -> Tuple[bool, Optional[Tuple[str, int, int, int, int, float]]]:
    """
    Returns (hand_on_ball, player_box).
    - When pos_bbox: hand_on_ball only if POSSESSOR has hand on ball; player_box = matched possessor box.
    - When no pos_bbox: hand_on_ball if anyone has hand on ball; player_box = that candidate.
    """
    if ball_bbox is None or not pose_results:
        return False, pos_bbox

    if pos_bbox is not None:
        matched_player = match_by_iou(pos_bbox, player_boxes, 0.1)
        if matched_player is None:
            return False, None
        for pose_bbox, keypoints in pose_results:
            if box_iou(pose_bbox, matched_player) >= 0.1:
                if hand_near_ball(ball_bbox, keypoints, hand_ball_distance):
                    return True, matched_player
                return False, matched_player
        return False, matched_player

    chosen = choose_player_with_hand_on_ball(ball_bbox, player_boxes, pose_results, hand_ball_distance)
    return (chosen is not None, chosen)


def main():
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s - %(levelname)s - %(message)s")

    sam_predictor: Optional["SamPredictor"] = None
    if args.segment_players:
        if args.sam_checkpoint is None:
            raise ValueError("--sam-checkpoint is required when --segment-players is set.")
        sam_predictor = load_sam_predictor(args.sam_checkpoint, args.device, args.sam_model)

    # Load main model (used for ball detection and optionally players)
    model = YOLO(str(args.model))
    names = model.names
    player_ids = get_player_class_ids(names)
    ball_ids = get_ball_class_ids(names)
    logging.info("Loaded model with classes: %s", names)
    logging.info("Using player class ids from main model: %s", player_ids)
    if not ball_ids:
        if args.input_ball_detections is None:
            raise RuntimeError("Model has no 'ball' class and no --input-ball-detections was provided.")
        logging.info("No 'ball' class in main model; will rely solely on --input-ball-detections.")
    else:
        logging.info("Using ball class ids: %s", ball_ids)

    # Pose model for joint detection (hand-on-ball possession)
    pose_model = YOLO(args.pose_model)
    logging.info("Loaded pose model: %s (hand-ball-distance=%.0f px)", args.pose_model, args.hand_ball_distance)

    out_video_path, out_txt_path = ensure_output_paths(args.video, args.output_video, args.output_txt)
    out_video_clean_path = out_video_path.with_name(out_video_path.stem + "_clean" + out_video_path.suffix)

    # Probe video for fps/size
    cap_probe = cv2.VideoCapture(str(args.video))
    fps = cap_probe.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap_probe.release()
    logging.info("Video fps=%.2f size=%dx%d", fps, width, height)

    writer = cv2.VideoWriter(
        str(out_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    writer_clean = cv2.VideoWriter(
        str(out_video_clean_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    possession_frames_needed = max(1, int(round(args.possession_window * fps)))
    possession_lost_needed = max(1, int(round(args.possession_lost_window * fps)))
    state: str = "NONE"  # NONE | CANDIDATE | POSSESSOR
    cand_bbox: Optional[Tuple[str, int, int, int, int, float]] = None
    cand_inside_count = 0
    pos_bbox: Optional[Tuple[str, int, int, int, int, float]] = None
    pos_outside_count = 0
    last_ball_bbox: Optional[Tuple[str, int, int, int, int, float]] = None
    segment_start: Optional[int] = None
    segment_init_bbox: Optional[Tuple[int, int, int, int]] = None
    segments: List[Tuple[int, int, Tuple[int, int, int, int]]] = []
    per_frame_possession: Dict[int, Optional[Tuple[str, int, int, int, int, float]]] = {}
    per_frame_player_boxes: Dict[int, List[Tuple[str, int, int, int, int, float]]] = {}
    per_frame_ball_boxes: Dict[int, List[Tuple[str, int, int, int, int, float]]] = {}
    per_frame_pose_results: Dict[int, List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]]] = {}

    use_inputs = args.input_player_detections is not None or args.input_ball_detections is not None

    pbar1 = tqdm(total=frame_count if frame_count > 0 else None, desc="Pass 1: detection + possession", unit="frame")

    if use_inputs:
        player_map = parse_detection_log(args.input_player_detections) if args.input_player_detections else {}
        ball_map = parse_detection_log(args.input_ball_detections) if args.input_ball_detections else {}
        cap = cv2.VideoCapture(str(args.video))
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 1) get ball bbox (highest conf) and optionally carry last for cropping
            ball_boxes = ball_map.get(frame_idx, [])
            ball_bbox = None
            if ball_boxes:
                ball_boxes_sorted = sorted(ball_boxes, key=lambda b: b[5], reverse=True)
                ball_bbox = ball_boxes_sorted[0]
                last_ball_bbox = ball_bbox
            else:
                ball_bbox = last_ball_bbox

            # 2) detect players (main model only)
            player_boxes: List[Tuple[str, int, int, int, int, float]] = []
            if state == "POSSESSOR" and pos_bbox is not None and args.ball_conditioned_players:
                crop, off_x, off_y = crop_around_box(frame, pos_bbox, scale=2.0)
                imgsz_player = rounded_imgsz_for_crop(crop, fallback=args.ball_crop_size)
                yolo_res = model.predict(
                    source=crop,
                    imgsz=imgsz_player,
                    conf=args.conf,
                    iou=args.iou,
                    device=args.device,
                    classes=player_ids,
                    verbose=False,
                )
                for r in yolo_res:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for b in r.boxes:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        conf = float(b.conf[0])
                        cls_id = int(b.cls[0])
                        name = names[cls_id]
                        player_boxes.append((name, int(x1) + off_x, int(y1) + off_y, int(x2) + off_x, int(y2) + off_y, conf))
            else:
                if args.ball_conditioned_players and ball_bbox is not None:
                    crop, off_x, off_y = crop_around_ball(frame, ball_bbox, args.ball_crop_size)
                    imgsz_ball = rounded_imgsz_for_crop(crop, fallback=args.ball_crop_size)
                    yolo_res = model.predict(
                        source=crop,
                        imgsz=imgsz_ball,
                        conf=args.conf,
                        iou=args.iou,
                        device=args.device,
                        classes=player_ids,
                        verbose=False,
                    )
                    for r in yolo_res:
                        if r.boxes is None or len(r.boxes) == 0:
                            continue
                        for b in r.boxes:
                            x1, y1, x2, y2 = b.xyxy[0].tolist()
                            conf = float(b.conf[0])
                            cls_id = int(b.cls[0])
                            name = names[cls_id]
                            player_boxes.append((name, int(x1) + off_x, int(y1) + off_y, int(x2) + off_x, int(y2) + off_y, conf))
                else:
                    player_boxes = player_map.get(frame_idx, [])

            # 3) run pose on each player bbox (players only, near ball)
            pose_results: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]] = []
            if player_boxes and ball_bbox is not None:
                pose_results = run_pose_on_player_boxes(
                    pose_model, frame, player_boxes, ball_bbox, args.device,
                    max_player_ball_dist=float(args.ball_crop_size) * 1.5,
                )

            # 4) state machine (pose-based: hand near ball)
            possession_box = None
            hand_on_ball, candidate_box = compute_possession_from_pose(
                ball_bbox, player_boxes, pose_results, pos_bbox, args.hand_ball_distance
            )
            if state == "POSSESSOR":
                pos_bbox = candidate_box
                if hand_on_ball and pos_bbox is not None:
                    pos_outside_count = 0
                    possession_box = pos_bbox
                else:
                    pos_outside_count += 1
                    if pos_outside_count >= possession_lost_needed:
                        if segment_start is not None and segment_init_bbox is not None:
                            segments.append((segment_start, frame_idx - 1, segment_init_bbox))
                        segment_start = None
                        segment_init_bbox = None
                        state = "NONE"
                        pos_bbox = None
                        pos_outside_count = 0
                    else:
                        if pos_bbox is not None:
                            if player_boxes:
                                pos_bbox = match_by_iou(pos_bbox, player_boxes, args.track_iou_threshold) or pos_bbox
                            possession_box = pos_bbox
            else:
                if state == "CANDIDATE" and player_boxes and cand_bbox is not None:
                    cand_bbox = match_by_iou(cand_bbox, player_boxes, args.track_iou_threshold) or cand_bbox
                if hand_on_ball and candidate_box is not None:
                    if state == "NONE":
                        state = "CANDIDATE"
                        cand_bbox = candidate_box
                        cand_inside_count = 1
                    elif state == "CANDIDATE":
                        if cand_bbox is not None and box_iou(cand_bbox, candidate_box) >= 0.1:
                            cand_bbox = candidate_box
                            cand_inside_count += 1
                        else:
                            cand_bbox = candidate_box
                            cand_inside_count = 1
                    if state == "CANDIDATE" and cand_inside_count >= possession_frames_needed:
                        state = "POSSESSOR"
                        pos_bbox = cand_bbox
                        pos_outside_count = 0
                        cand_bbox = None
                        cand_inside_count = 0
                        possession_box = pos_bbox
                        segment_start = frame_idx
                        _, x1, y1, x2, y2, _ = pos_bbox
                        segment_init_bbox = (x1, y1, x2, y2)
                else:
                    state = "NONE"
                    cand_bbox = None
                    cand_inside_count = 0

            ball_boxes_for_frame = ball_map.get(frame_idx, [])
            per_frame_player_boxes[frame_idx] = player_boxes
            per_frame_ball_boxes[frame_idx] = ball_boxes_for_frame
            per_frame_possession[frame_idx] = possession_box
            per_frame_pose_results[frame_idx] = pose_results
            frame_idx += 1
            pbar1.update(1)
        cap.release()
        if state == "POSSESSOR" and segment_start is not None and segment_init_bbox is not None:
            segments.append((segment_start, frame_idx - 1, segment_init_bbox))
    else:
        frame_idx = 0
        state_y = "NONE"
        cand_y: Optional[Tuple[str, int, int, int, int, float]] = None
        cand_inside_y = 0
        pos_y: Optional[Tuple[str, int, int, int, int, float]] = None
        pos_out_y = 0
        last_ball_y: Optional[Tuple[str, int, int, int, int, float]] = None
        segment_start_y: Optional[int] = None
        segment_init_bbox_y: Optional[Tuple[int, int, int, int]] = None
        for result in model.track(
            source=str(args.video),
            stream=True,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            tracker=args.tracker,
            verbose=False,
            persist=True,
        ):
            img = result.orig_img
            boxes = result.boxes
            player_boxes = []
            ball_boxes = []

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    name = names[cls_id]
                    entry = (name, int(x1), int(y1), int(x2), int(y2), conf)
                    if cls_id in player_ids:
                        player_boxes.append(entry)
                    if cls_id in ball_ids:
                        ball_boxes.append(entry)

            ball_bbox_y = None
            if ball_boxes:
                ball_sel = sorted(ball_boxes, key=lambda b: b[5], reverse=True)[0]
                ball_bbox_y = ball_sel
                last_ball_y = ball_sel
            else:
                ball_bbox_y = last_ball_y

            pose_results_y: List[Tuple[Tuple[str, int, int, int, int, float], np.ndarray]] = []
            if player_boxes and ball_bbox_y is not None:
                pose_results_y = run_pose_on_player_boxes(
                    pose_model, img, player_boxes, ball_bbox_y, args.device,
                    max_player_ball_dist=float(args.ball_crop_size) * 1.5,
                )

            possession_box = None
            hand_on_ball_y, candidate_box_y = compute_possession_from_pose(
                ball_bbox_y, player_boxes, pose_results_y, pos_y, args.hand_ball_distance
            )
            if state_y == "POSSESSOR":
                pos_y = candidate_box_y
                if hand_on_ball_y and pos_y is not None:
                    pos_out_y = 0
                    possession_box = pos_y
                else:
                    pos_out_y += 1
                    if pos_out_y >= possession_lost_needed:
                        if segment_start_y is not None and segment_init_bbox_y is not None:
                            segments.append((segment_start_y, frame_idx - 1, segment_init_bbox_y))
                        segment_start_y = None
                        segment_init_bbox_y = None
                        state_y = "NONE"
                        pos_y = None
                        pos_out_y = 0
                    else:
                        if pos_y is not None:
                            if player_boxes:
                                pos_y = match_by_iou(pos_y, player_boxes, args.track_iou_threshold) or pos_y
                            possession_box = pos_y
            else:
                if state_y == "CANDIDATE" and player_boxes and cand_y is not None:
                    cand_y = match_by_iou(cand_y, player_boxes, args.track_iou_threshold) or cand_y
                if hand_on_ball_y and candidate_box_y is not None:
                    if state_y == "NONE":
                        state_y = "CANDIDATE"
                        cand_y = candidate_box_y
                        cand_inside_y = 1
                    elif state_y == "CANDIDATE":
                        if cand_y is not None and box_iou(cand_y, candidate_box_y) >= 0.1:
                            cand_y = candidate_box_y
                            cand_inside_y += 1
                        else:
                            cand_y = candidate_box_y
                            cand_inside_y = 1
                    if state_y == "CANDIDATE" and cand_inside_y >= possession_frames_needed:
                        state_y = "POSSESSOR"
                        pos_y = cand_y
                        pos_out_y = 0
                        cand_y = None
                        cand_inside_y = 0
                        possession_box = pos_y
                        segment_start_y = frame_idx
                        _, x1, y1, x2, y2, _ = pos_y
                        segment_init_bbox_y = (x1, y1, x2, y2)
                else:
                    state_y = "NONE"
                    cand_y = None
                    cand_inside_y = 0

            per_frame_player_boxes[frame_idx] = player_boxes
            per_frame_ball_boxes[frame_idx] = ball_boxes
            per_frame_possession[frame_idx] = possession_box
            per_frame_pose_results[frame_idx] = pose_results_y
            frame_idx += 1
            pbar1.update(1)
        if state_y == "POSSESSOR" and segment_start_y is not None and segment_init_bbox_y is not None:
            segments.append((segment_start_y, frame_idx - 1, segment_init_bbox_y))

    pbar1.close()

    # Run SAMURAI on segments
    logging.info("Running SAMURAI for %d possession segment(s)...", len(segments))
    mask_map = _run_samurai_for_segments(args.video, segments, args.samurai_model_path, str(args.device))
    n_masks = sum(1 for m in mask_map.values() if m[0] is not None and m[0].any())
    logging.info("SAMURAI produced masks for %d frames", n_masks)

    mask_color = tuple(args.samurai_mask_color)

    # Pass 2: render
    with out_txt_path.open("w", encoding="utf-8") as fh:
        cap = cv2.VideoCapture(str(args.video))
        frame_idx = 0
        pbar2 = tqdm(total=frame_count if frame_count > 0 else None, desc="Pass 2: render", unit="frame")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            player_boxes = per_frame_player_boxes.get(frame_idx, [])
            ball_boxes = per_frame_ball_boxes.get(frame_idx, [])
            possession_box = per_frame_possession.get(frame_idx)
            pose_results = per_frame_pose_results.get(frame_idx, [])

            det_strings = [f"{n},{x1},{y1},{x2},{y2},{c:.3f}" for n, x1, y1, x2, y2, c in player_boxes]
            write_detection_line(fh, frame_idx, det_strings)

            frame_to_draw = frame
            display_possession_box = possession_box
            sam_bbox_this_frame: Optional[Tuple[int, int, int, int]] = None
            if frame_idx in mask_map and mask_map[frame_idx][0] is not None:
                mask = mask_map[frame_idx][0]
                if mask is not None and mask.any():
                    frame_to_draw = _apply_possessor_mask(
                        frame, mask, mask_color, alpha=args.samurai_mask_alpha
                    )
                    sam_bbox = mask_map[frame_idx][1]
                    if sam_bbox is not None:
                        sam_bbox_this_frame = sam_bbox
                        conf = float(possession_box[5]) if possession_box is not None else 1.0
                        display_possession_box = ("possessor", sam_bbox[0], sam_bbox[1], sam_bbox[2], sam_bbox[3], conf)

            # When SAMURAI provides the possessor, don't draw the possessor from YOLO (exclude overlapping boxes)
            player_boxes_to_draw = player_boxes
            if sam_bbox_this_frame is not None:
                sam_box_tuple = ("possessor", sam_bbox_this_frame[0], sam_bbox_this_frame[1], sam_bbox_this_frame[2], sam_bbox_this_frame[3], 1.0)
                player_boxes_to_draw = [pb for pb in player_boxes if box_iou(pb, sam_box_tuple) < 0.5]

            if sam_predictor is not None and args.segment_players:
                seg_target = select_closest_player_to_ball(player_boxes_to_draw, ball_boxes)
                seg_boxes = [seg_target] if seg_target is not None else []
                frame_to_draw = apply_player_segmentation(frame_to_draw, seg_boxes, sam_predictor)

            annotated = annotate_frame(
                frame_to_draw, player_boxes_to_draw, ball_boxes, possession_box=display_possession_box,
                pose_results=pose_results if args.draw_pose_keypoints else None,
                draw_pose_keypoints=args.draw_pose_keypoints,
            )
            writer.write(annotated)

            clean_frame = frame_to_draw if (frame_idx in mask_map and mask_map[frame_idx][0] is not None and mask_map[frame_idx][0].any()) else frame
            clean_players = [display_possession_box] if display_possession_box is not None else []
            clean = annotate_frame(
                clean_frame, clean_players, ball_boxes, possession_box=display_possession_box,
                pose_results=pose_results if args.draw_pose_keypoints else None,
                draw_pose_keypoints=args.draw_pose_keypoints,
            )
            writer_clean.write(clean)

            frame_idx += 1
            pbar2.update(1)
        cap.release()
        pbar2.close()

    writer.release()
    logging.info("Saved annotated video to %s", out_video_path)
    logging.info("Saved detections to %s", out_txt_path)


if __name__ == "__main__":
    main()


