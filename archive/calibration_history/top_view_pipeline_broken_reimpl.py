#!/usr/bin/env python3
"""
tactical_view_kalicalib.py

Input:  broadcast basketball clip (mp4)
Output: tactical (top-down) video with players as dots

Court calibration: KaliCalib-style (heatmaps -> center-of-mass -> RANSAC homography)
Players: YOLOv8 pretrained person detector (ultralytics)

Example:
  python tactical_view_kalicalib.py \
    --input in.mp4 --output out.mp4 \
    --kalicalib-weights model_challenge.pth \
    --device mps

Deps:
  pip install numpy opencv-python ultralytics
  pip install torch torchvision  # install appropriate build for your system
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

# -----------------------------
# Court template + keypoint grid
# -----------------------------

@dataclass(frozen=True)
class CourtDims:
    length_m: float = 28.0  # FIBA
    width_m: float = 15.0   # FIBA


def perspective_aware_width_positions(
    W: float, N: int, w0: float = 1.75
) -> np.ndarray:
    """
    Paper's idea (KaliCalib): spacing between consecutive keypoints along the
    court *width axis* follows an arithmetic progression w_i = w0 + i*r.

    We solve r so that sum(w_i, i=0..N-2) = W.
    """
    if N < 2:
        raise ValueError("N must be >= 2")
    # paper formula (with n == N)
    r = (2.0 / (N - 2)) * ((W / (N - 1)) - w0) if N > 2 else 0.0
    # build cumulative positions
    pos = [0.0]
    for i in range(N - 1):
        wi = w0 + i * r
        pos.append(pos[-1] + wi)
    pos = np.array(pos, dtype=np.float32)
    # numerical drift correction
    pos *= (W / pos[-1])
    return pos


def make_court_keypoints_grid(
    dims: CourtDims,
    nx_len: int = 13,   # 13 * 7 = 91
    ny_wid: int = 7,
    w0: float = 1.75,
) -> np.ndarray:
    """
    Returns (K,2) court keypoints in meters.
    We assume K = nx_len * ny_wid = 91 (as in paper).
    Order: row-major over width (y), then length (x).
    """
    xs = np.linspace(0.0, dims.length_m, nx_len, dtype=np.float32)
    ys = perspective_aware_width_positions(dims.width_m, ny_wid, w0=w0)
    pts = []
    for y in ys:
        for x in xs:
            pts.append([x, y])
    return np.array(pts, dtype=np.float32)  # (K,2)


# -----------------------------
# KaliCalib-like network (paper-faithful reimplementation)
# -----------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):  # noqa: D401
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # pad if needed
        if x.shape[-2:] != skip.shape[-2:]:
            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class KaliCalibNet(nn.Module):
    """
    Encoder: ResNet-18
    Decoder: 3 upsampling stages back to 1/4 resolution + refinement conv.
    Output: C classes (K keypoints + background + 2 baskets).
    """
    def __init__(self, num_classes: int = 94):
        super().__init__()
        enc = resnet18(weights=None)
        self.conv1 = enc.conv1
        self.bn1 = enc.bn1
        self.relu = enc.relu
        self.maxpool = enc.maxpool
        self.layer1 = enc.layer1  # stride 4
        self.layer2 = enc.layer2  # stride 8
        self.layer3 = enc.layer3  # stride 16
        self.layer4 = enc.layer4  # stride 32

        self.up1 = UpBlock(in_ch=512, skip_ch=256, out_ch=256)  # 32->16
        self.up2 = UpBlock(in_ch=256, skip_ch=128, out_ch=128)  # 16->8
        self.up3 = UpBlock(in_ch=128, skip_ch=64,  out_ch=64)   # 8->4

        self.refine = ConvBlock(64, 64)  # "4th deconv layer" in paper can be refinement
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))   # /2
        x = self.maxpool(x)                      # /4
        s1 = self.layer1(x)                      # /4
        s2 = self.layer2(s1)                     # /8
        s3 = self.layer3(s2)                     # /16
        s4 = self.layer4(s3)                     # /32

        d = self.up1(s4, s3)                     # /16
        d = self.up2(d, s2)                      # /8
        d = self.up3(d, s1)                      # /4
        d = self.refine(d)                       # /4
        return self.head(d)                      # (B,C,H/4,W/4)


def load_checkpoint(model: nn.Module, ckpt_path: Path, device: torch.device) -> None:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt

    # Strip "module." (DDP) if present
    new_state = {}
    for k, v in state.items():
        nk = k.replace("module.", "")
        new_state[nk] = v

    missing, unexpected = model.load_state_dict(new_state, strict=False)
    if len(unexpected) > 50:
        raise RuntimeError(
            "Checkpoint/model mismatch looks large.\n"
            f"Unexpected keys (sample): {unexpected[:10]}\n"
            f"Missing keys (sample): {missing[:10]}\n"
            "You likely need to adjust KaliCalibNet to match the repo."
        )


# -----------------------------
# Heatmaps -> keypoint coords -> homography
# -----------------------------

def heatmap_center_of_mass(prob_hw: torch.Tensor) -> Tuple[float, float, float]:
    """
    prob_hw: (H,W) nonnegative, sum not necessarily 1.
    Returns (x, y, peak) in heatmap coordinates.
    """
    H, W = prob_hw.shape
    peak = float(prob_hw.max().item())
    s = prob_hw.sum().clamp_min(1e-9)

    ys = torch.arange(H, device=prob_hw.device, dtype=prob_hw.dtype)
    xs = torch.arange(W, device=prob_hw.device, dtype=prob_hw.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    x = float((prob_hw * xx).sum().div(s).item())
    y = float((prob_hw * yy).sum().div(s).item())
    return x, y, peak


def infer_homography(
    model: nn.Module,
    frame_bgr_960x540: np.ndarray,
    court_kpts_xy_m: np.ndarray,
    device: torch.device,
    num_kpts: int = 91,
    downscale: int = 4,
    ransac_thresh_px: float = 35.0,
    min_peak: float = 0.01,
) -> Optional[np.ndarray]:
    """
    Returns H (3x3) mapping court->image (in the resized 960x540 frame coordinates),
    or None if failed.
    """
    # BGR->RGB, to float
    rgb = cv2.cvtColor(frame_bgr_960x540, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).to(device=device, dtype=torch.float32) / 255.0
    x = x.permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)

    # ImageNet normalization (common for ResNet backbones)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = (x - mean) / std

    with torch.inference_mode():
        logits = model(x)  # (1,C,H/4,W/4)

    # softmax over classes per pixel (as described in paper)
    prob = torch.softmax(logits[0], dim=0)  # (C,Hh,Wh)
    Hh, Wh = prob.shape[-2], prob.shape[-1]

    img_pts = []
    court_pts = []

    for k in range(num_kpts):
        xh, yh, peak = heatmap_center_of_mass(prob[k])
        if peak < min_peak:
            continue
        xi = (xh + 0.5) * downscale
        yi = (yh + 0.5) * downscale
        img_pts.append([xi, yi])
        court_pts.append(court_kpts_xy_m[k].tolist())

    if len(img_pts) < 4:
        return None

    img_pts = np.array(img_pts, dtype=np.float32)
    court_pts = np.array(court_pts, dtype=np.float32)

    Hmat, mask = cv2.findHomography(
        court_pts, img_pts, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px
    )
    if Hmat is None:
        return None
    return Hmat.astype(np.float32)


def project_points_image_to_court(
    H_court_to_img: np.ndarray,
    pts_img_xy: np.ndarray,
) -> np.ndarray:
    """pts_img_xy: (N,2) in image coords. Returns (N,2) in court coords."""
    H_inv = np.linalg.inv(H_court_to_img)
    pts = np.hstack([pts_img_xy.astype(np.float32), np.ones((len(pts_img_xy), 1), np.float32)])
    q = (H_inv @ pts.T).T
    q = q[:, :2] / q[:, 2:3]
    return q.astype(np.float32)


# -----------------------------
# Tactical view rendering
# -----------------------------

def draw_simple_court(canvas: np.ndarray, dims: CourtDims) -> None:
    """
    Minimal court drawing: outer rectangle + half-court line.
    canvas is BGR.
    """
    h, w = canvas.shape[:2]
    # margins
    m = int(0.04 * min(h, w))
    x0, y0 = m, m
    x1, y1 = w - m, h - m

    # outer
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (240, 240, 240), 2)

    # half-court line
    mid_x = int(x0 + (x1 - x0) * 0.5)
    cv2.line(canvas, (mid_x, y0), (mid_x, y1), (240, 240, 240), 2)

    # center circle (approx)
    r = int(0.10 * (y1 - y0))
    cv2.circle(canvas, (mid_x, (y0 + y1) // 2), r, (240, 240, 240), 2)


def court_xy_to_canvas_uv(
    xy_m: np.ndarray,
    dims: CourtDims,
    out_w: int,
    out_h: int,
) -> Tuple[int, int]:
    """Map (x,y) in meters to pixel coords on the tactical canvas."""
    # normalized
    xn = float(xy_m[0] / dims.length_m)
    yn = float(xy_m[1] / dims.width_m)

    # margins to match draw_simple_court
    m = int(0.04 * min(out_w, out_h))
    x0, y0 = m, m
    x1, y1 = out_w - m, out_h - m

    u = int(x0 + xn * (x1 - x0))
    v = int(y0 + yn * (y1 - y0))
    return u, v


# -----------------------------
# Main
# -----------------------------

def pick_device(s: str) -> torch.device:
    s = s.lower()
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)

    ap.add_argument("--kalicalib-weights", type=str, required=True,
                    help="Path to model_challenge.pth or model_test.pth from KaliCalib repo.")
    ap.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda|mps")

    ap.add_argument("--calib-every", type=int, default=3,
                    help="Estimate homography every N frames (reuse last good in between).")
    ap.add_argument("--tactical-size", type=str, default="960x540", help="WxH output tactical frame size.")
    ap.add_argument("--yolo-model", type=str, default="yolov8n.pt", help="Ultralytics model path/name.")
    ap.add_argument("--yolo-conf", type=float, default=0.25)

    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    w_path = Path(args.kalicalib_weights)

    device = pick_device(args.device)
    print(f"[INFO] Input: {in_path}")
    print(f"[INFO] Output (tactical): {out_path}")
    debug_out_path = out_path.with_name(out_path.stem + "_debug" + out_path.suffix)
    print(f"[INFO] Output (debug detections): {debug_out_path}")
    print(f"[INFO] Device: {device}")

    # Video I/O
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {in_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_w, out_h = map(int, args.tactical_size.lower().split("x"))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))
    writer_debug = cv2.VideoWriter(str(debug_out_path), fourcc, fps, (in_w, in_h))

    # Court + keypoints
    dims = CourtDims()
    court_kpts = make_court_keypoints_grid(dims, nx_len=13, ny_wid=7, w0=1.75)
    num_kpts = court_kpts.shape[0]  # 91

    # KaliCalib-style model
    # classes = 91 keypoints + background + 2 baskets = 94 (per paper)
    model = KaliCalibNet(num_classes=94).to(device).eval()
    load_checkpoint(model, w_path, device)

    # Player detector (pretrained)
    from ultralytics import YOLO
    yolo = YOLO(args.yolo_model)

    # Homography caching
    last_H = None

    # coordinate scaling to 960x540 (paper input size)
    calib_w, calib_h = 960, 540
    sx = calib_w / float(in_w)
    sy = calib_h / float(in_h)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[INFO] End of video reached.")
            break

        print(f"[FRAME {frame_idx}] Start.")
        frame_small = cv2.resize(frame, (calib_w, calib_h), interpolation=cv2.INTER_AREA)

        # (1) Homography update
        if (frame_idx % max(1, args.calib_every) == 0) or (last_H is None):
            print(f"[FRAME {frame_idx}] Estimating homography.")
            H = infer_homography(
                model=model,
                frame_bgr_960x540=frame_small,
                court_kpts_xy_m=court_kpts,
                device=device,
                num_kpts=num_kpts,
                downscale=4,
                ransac_thresh_px=35.0,  # paper value
                min_peak=0.01,
            )
            if H is not None:
                last_H = H
                print(f"[FRAME {frame_idx}] Homography updated.")
            else:
                print(f"[FRAME {frame_idx}] Homography estimation FAILED; reusing last good.")

        # Prepare tactical canvas
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        draw_simple_court(canvas, dims)

        # (2) Player detection (run on original frame for best bbox quality)
        print(f"[FRAME {frame_idx}] Running YOLO detection.")
        results = yolo.predict(frame, conf=args.yolo_conf, verbose=False)
        debug_frame = frame.copy()
        if len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                # keep only class==0 "person" in COCO
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None

                feet_pts_small = []
                person_count = 0
                for idx, ((x1, y1, x2, y2), c) in enumerate(zip(xyxy, cls)):
                    if c != 0:
                        continue
                    person_count += 1
                    conf_txt = ""
                    if confs is not None:
                        conf_txt = f"{confs[idx]:.2f}"
                    cv2.rectangle(
                        debug_frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2,
                    )
                    if conf_txt:
                        cv2.putText(
                            debug_frame,
                            conf_txt,
                            (int(x1), int(max(y1 - 5, 0))),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1,
                            cv2.LINE_AA,
                        )
                    fx = 0.5 * (x1 + x2)
                    fy = y2
                    # map to 960x540 coords
                    feet_pts_small.append([fx * sx, fy * sy])

                if len(feet_pts_small) > 0 and last_H is not None:
                    feet_pts_small = np.array(feet_pts_small, dtype=np.float32)
                    pts_court = project_points_image_to_court(last_H, feet_pts_small)

                    for p in pts_court:
                        x_m, y_m = float(p[0]), float(p[1])
                        if (0.0 <= x_m <= dims.length_m) and (0.0 <= y_m <= dims.width_m):
                            u, v = court_xy_to_canvas_uv(p, dims, out_w, out_h)
                            cv2.circle(canvas, (u, v), 6, (255, 255, 255), -1)
                print(
                    f"[FRAME {frame_idx}] Detections: {person_count} persons; "
                    f"homography={'ok' if last_H is not None else 'missing'}."
                )
            else:
                print(
                    f"[FRAME {frame_idx}] No usable detections or missing homography "
                    f"(boxes={len(boxes) if boxes is not None else 0}, H={last_H is not None})."
                )
        else:
            print(f"[FRAME {frame_idx}] YOLO returned no results.")

        writer.write(canvas)
        writer_debug.write(debug_frame)
        frame_idx += 1

    cap.release()
    writer.release()
    writer_debug.release()
    print(f"[OK] Wrote: {out_path}")
    print(f"[OK] Wrote: {debug_out_path}")


if __name__ == "__main__":
    main()
