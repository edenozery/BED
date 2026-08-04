import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch


# ImageNet normalization (as used in the paper)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def try_load_model(model_path: str, device: torch.device):
    """
    Tries multiple common checkpoint formats:
      1) TorchScript (.pt / .torchscript)
      2) torch.load() returning a nn.Module
      3) torch.load() returning dict containing 'model' (nn.Module)
    If it's a pure state_dict dict, you'll need KaliCalib's code to build the model.
    """
    model_path = str(model_path)

    # 1) TorchScript
    try:
        m = torch.jit.load(model_path, map_location=device)
        m.eval()
        return m
    except Exception:
        pass

    # 2) torch.load
    ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, torch.nn.Module):
        ckpt.eval()
        return ckpt

    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], torch.nn.Module):
        m = ckpt["model"].to(device)
        m.eval()
        return m

    # If it's a state_dict-only checkpoint, we can't build the model without KaliCalib's code.
    raise RuntimeError(
        "Could not directly load a runnable model.\n"
        "Your checkpoint looks like a 'state_dict only' file.\n\n"
        "Fix options:\n"
        "1) Export the model to TorchScript and pass that .pt file here.\n"
        "2) Run this script inside the KaliCalib repo and import their model builder."
    )


def preprocess_frame_bgr(frame_bgr: np.ndarray, out_w: int, out_h: int) -> torch.Tensor:
    """
    frame_bgr -> resized RGB float tensor normalized with ImageNet stats.
    Output: torch tensor [1,3,H,W]
    """
    resized = cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(rgb, (2, 0, 1))  # [3,H,W]
    x = torch.from_numpy(chw).unsqueeze(0)  # [1,3,H,W]
    return x


def logits_to_keypoints_center_of_mass(logits: torch.Tensor,
                                       background_index: int = -1,
                                       min_peak: float = 0.02):
    """
    logits: [1,C,h,w] (raw scores)
    We apply softmax over channel dim -> probabilities per pixel for each class.
    Then per keypoint heatmap (channel), take COM (center of mass).

    Returns:
      keypoints: list of tuples (k, x, y, conf) in heatmap coordinates
    """
    assert logits.ndim == 4 and logits.shape[0] == 1, f"Expected [1,C,h,w], got {tuple(logits.shape)}"

    probs = torch.softmax(logits, dim=1)[0]  # [C,h,w]
    C, h, w = probs.shape

    # choose which channels are keypoints (exclude background)
    bg = background_index if background_index >= 0 else (C + background_index)
    kp_channels = [c for c in range(C) if c != bg]

    # coordinate grids
    ys = torch.arange(h, device=probs.device, dtype=torch.float32).view(h, 1).expand(h, w)
    xs = torch.arange(w, device=probs.device, dtype=torch.float32).view(1, w).expand(h, w)

    keypoints = []
    for idx, c in enumerate(kp_channels):
        hm = probs[c]  # [h,w]
        conf = float(hm.max().item())
        if conf < min_peak:
            continue

        mass = hm.sum()
        if float(mass.item()) <= 1e-8:
            continue

        x = float((hm * xs).sum().item() / mass.item())
        y = float((hm * ys).sum().item() / mass.item())

        # idx = 0..(num_keypoints-1) => your "keypoint number"
        keypoints.append((idx, x, y, conf))

    return keypoints, (h, w)


def draw_keypoints(frame_bgr: np.ndarray,
                   keypoints_hw,
                   heatmap_size_hw,
                   infer_size_wh,
                   dot_radius: int = 8):
    """
    Draw keypoints on the ORIGINAL frame.
    keypoints are in heatmap coordinates (h,w).
    We map: heatmap -> inference resized image -> original image.
    """
    H0, W0 = frame_bgr.shape[:2]
    hm_h, hm_w = heatmap_size_hw
    infer_w, infer_h = infer_size_wh  # note: wh order

    # scale heatmap coords to inference resized coords
    sx_hm_to_infer = infer_w / float(hm_w)
    sy_hm_to_infer = infer_h / float(hm_h)

    # scale inference coords to original coords
    sx_infer_to_orig = W0 / float(infer_w)
    sy_infer_to_orig = H0 / float(infer_h)

    out = frame_bgr.copy()

    for (k, x_hm, y_hm, conf) in keypoints_hw:
        x_infer = x_hm * sx_hm_to_infer
        y_infer = y_hm * sy_hm_to_infer

        x0 = int(round(x_infer * sx_infer_to_orig))
        y0 = int(round(y_infer * sy_infer_to_orig))

        # big dot
        cv2.circle(out, (x0, y0), dot_radius, (0, 255, 0), thickness=-1)

        # label text
        txt = str(k)
        cv2.putText(out, txt, (x0 + 10, y0 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 2, cv2.LINE_AA)

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to broadcast video (mp4/avi/...)")
    ap.add_argument("--model", required=True, help="Path to trained heatmap model (.pt TorchScript or full pickled model)")
    ap.add_argument("--output", default=None, help="Output video path. Default: <video>_kps.mp4")

    ap.add_argument("--infer_w", type=int, default=960, help="Inference resize width (paper uses 960)")
    ap.add_argument("--infer_h", type=int, default=540, help="Inference resize height (paper uses 540)")

    ap.add_argument("--min_peak", type=float, default=0.02, help="Min heatmap peak prob to accept a keypoint")
    ap.add_argument("--background_index", type=int, default=-1, help="Background channel index (default: last channel)")
    ap.add_argument("--stride", type=int, default=1, help="Process every N-th frame (1=all frames)")
    args = ap.parse_args()

    video_path = Path(args.video)
    assert video_path.exists(), f"Video not found: {video_path}"

    if args.output is None:
        out_path = video_path.with_name(video_path.stem + "_kps.mp4")
    else:
        out_path = Path(args.output)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = try_load_model(args.model, device).to(device)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    frame_idx = 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % args.stride != 0:
                writer.write(frame)
                frame_idx += 1
                continue

            x = preprocess_frame_bgr(frame, args.infer_w, args.infer_h).to(device)

            # forward
            out = model(x)

            # unwrap common formats
            if isinstance(out, (tuple, list)):
                logits = out[0]
            elif isinstance(out, dict):
                # try common keys
                if "logits" in out:
                    logits = out["logits"]
                elif "heatmaps" in out:
                    logits = out["heatmaps"]
                else:
                    # fallback: first tensor-like value
                    logits = next(v for v in out.values() if torch.is_tensor(v))
            else:
                logits = out

            if not torch.is_tensor(logits):
                raise RuntimeError(f"Model output is not a tensor. Got type: {type(logits)}")

            keypoints, (hm_h, hm_w) = logits_to_keypoints_center_of_mass(
                logits,
                background_index=args.background_index,
                min_peak=args.min_peak
            )

            frame_drawn = draw_keypoints(
                frame,
                keypoints_hw=keypoints,
                heatmap_size_hw=(hm_h, hm_w),
                infer_size_wh=(args.infer_w, args.infer_h),
                dot_radius=8
            )

            writer.write(frame_drawn)
            frame_idx += 1

    cap.release()
    writer.release()
    print(f"[OK] Saved: {out_path}")


if __name__ == "__main__":
    main()
