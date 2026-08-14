#!/usr/bin/env python3
"""Scan a video with the release-aligned model: detection and timing from one curve.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/release_scan_video.py --render out.mp4

The model was trained on 1.5 s ball-centred clips with the release at the **centre**, so
sliding it across a video gives a curve whose peak position IS the release time -- no
second stage and no offset correction, unlike the 5 s classifier whose response is a
plateau that needs kinematics to localise.

Crops are built exactly as in training (560 px, tracking the ball, ball centred in every
frame, 32 samples over 1.5 s = 21 Hz). Feeding a different framing would be the same
off-distribution mistake that made the 5 s model fire on 93% of a game.

Held-out performance of the model itself: test ROC-AUC 0.9577 +/- 0.0054 (3 seeds).
But note occlusion attribution shows it keys on the BALL'S CONTEXT AT THE CLIP END, not
the shooting motion -- importance at the release frame is 0.01 against 0.97 at the last
frame. So a peak here marks "a shot happened around now", and its alignment to the true
release is inherited from the training layout rather than learned.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

CACHE = Path("outputs/cache/finals2025_0-2013_c0.1")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/release_model/s0/best_model.pt"))
    ap.add_argument("--reference", type=Path, default=Path("outputs/pipeline_final.json"))
    ap.add_argument("--window-sec", type=float, default=1.5)
    ap.add_argument("--stride-sec", type=float, default=0.25)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-separation-sec", type=float, default=1.5)
    ap.add_argument("--prominence", type=float, default=0.15)
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/release_scan.json"))
    return ap.parse_args()


def find_peaks(times, probs, threshold, min_sep, prominence):
    p = np.asarray(probs)
    cands = []
    for i in range(len(p)):
        if p[i] < threshold:
            continue
        left, right = p[max(0, i - 3):i], p[i + 1:i + 4]
        if (left.size and p[i] < left.max()) or (right.size and p[i] < right.max()):
            continue
        base = max(left.min() if left.size else 0.0, right.min() if right.size else 0.0)
        if p[i] - base < prominence:
            continue
        cands.append(i)
    kept = []
    for i in sorted(cands, key=lambda j: -p[j]):
        if all(abs(times[i] - times[j]) >= min_sep for j in kept):
            kept.append(i)
    return sorted(kept)


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.video_io import VideoReader
    from bed.data_prep.crop_clips import crop_around
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.training.train_video_clip import build_model

    args = parse_args()
    frames = []
    with VideoReader(args.video) as reader:
        fps = reader.fps
        for i, f in enumerate(reader.frames()):
            if i >= args.end:
                break
            frames.append(f)
    track = {}
    for det in read_jsonl(CACHE / "ball_track.jsonl"):
        if 0 <= det.frame < len(frames):
            track[det.frame] = det.center
    keys = sorted(track)

    device = torch.device(resolve_device(None))
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck.get("config", {}) or {}
    num_frames, resize = cfg.get("num_frames", 32), cfg.get("resize", 112)
    crop_px = int(round(560 * frames[0].shape[0] / 720))   # 560px was calibrated at 720p
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    print(f"window {args.window_sec}s, stride {args.stride_sec}s, crop {crop_px}px "
          f"({num_frames} samples = {num_frames / args.window_sec:.1f} Hz)", flush=True)

    span = int(args.window_sec * fps)
    stride = max(1, int(args.stride_sec * fps))
    centres = list(range(span // 2, len(frames) - span // 2, stride))
    variants, times = [], []
    for c in centres:
        idx = [int(np.clip(round(v), 0, len(frames) - 1))
               for v in np.linspace(c - span // 2, c + span // 2 - 1, num_frames)]
        last, crops = None, None
        crops = []
        for i in idx:
            if keys:
                n = min(keys, key=lambda k: abs(k - i))
                if abs(n - i) <= 2:
                    last = track[n]
            centre = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
            crops.append(crop_around(frames[i], centre, crop_px, resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        variants.append(((x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD))
        times.append(c / fps)

    probs = []
    with torch.no_grad():
        for i in range(0, len(variants), args.batch):
            batch = torch.stack(variants[i:i + args.batch]).to(device)
            probs.extend(float(v) for v in torch.softmax(model(batch), dim=1)[:, 1].cpu())
            if (i // args.batch) % 8 == 0:
                print(f"  {min(i + args.batch, len(variants))}/{len(variants)}", flush=True)
    probs = np.array(probs)

    peaks = find_peaks(times, probs, args.threshold, args.min_separation_sec, args.prominence)
    print(f"\ncurve: min {probs.min():.2f} median {np.median(probs):.2f} max {probs.max():.2f}"
          f"  above {args.threshold}: {(probs >= args.threshold).mean():.2f}")
    print(f"{len(peaks)} peaks\n")

    ref = []
    if args.reference.exists():
        r = json.loads(args.reference.read_text())
        ref = [s["release_time"] for s in r["shots"]]
    print(f"{'peak':>8}{'prob':>7}   nearest kinematic release")
    for i in peaks:
        if ref:
            near = min(ref, key=lambda t: abs(t - times[i]))
            print(f"{times[i]:>7.2f}s{probs[i]:>7.2f}   {near:6.2f}s  (d={times[i] - near:+.2f}s)")
        else:
            print(f"{times[i]:>7.2f}s{probs[i]:>7.2f}")
    if ref:
        matched = sum(1 for t in ref if any(abs(times[i] - t) <= 1.0 for i in peaks))
        d = [min(abs(times[i] - t) for i in peaks) for t in ref
             if any(abs(times[i] - t) <= 1.0 for i in peaks)]
        print(f"\nrecovered {matched}/{len(ref)} kinematic shots within 1.0s; "
              f"extra peaks {max(0, len(peaks) - matched)}")
        if d:
            print(f"timing vs kinematic release: mean {np.mean(d):.2f}s")

    args.out.write_text(json.dumps({
        "times": [round(t, 3) for t in times], "probs": [round(float(p), 4) for p in probs],
        "peaks": [{"time": round(times[i], 3), "prob": round(float(probs[i]), 4)} for i in peaks],
    }, indent=1))
    print(f"\nwrote {args.out}")
    if args.render:
        render(args, frames, track, keys, times, probs, peaks, ref, fps)
    return 0


PEAK = (255, 120, 255)
KIN = (0, 165, 255)
BALL = (0, 255, 0)


def render(args, frames, track, keys, times, probs, peaks, ref, fps):
    import cv2

    h, w = frames[0].shape[:2]
    args.render.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total = len(frames)
    sy, sh = h - 110, 90
    curve = np.interp(np.arange(total) / fps, times, probs)
    ptimes = [times[i] for i in peaks]
    flash = int(0.5 * fps)

    for i, frame in enumerate(frames):
        c = frame.copy()
        if keys:
            n = min(keys, key=lambda k: abs(k - i))
            if abs(n - i) <= 2:
                cv2.circle(c, (int(track[n][0]), int(track[n][1])), 30, BALL, 3)
        for pt in ptimes:
            if 0 <= i - int(pt * fps) < flash:
                cv2.rectangle(c, (0, 0), (w - 1, h - 1), PEAK, 6)
                t = f"SHOT RELEASE  t={pt:.2f}s"
                (tw, th), b = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
                cv2.rectangle(c, (52, 150 - th - 10), (60 + tw + 8, 150 + b + 10), (0, 0, 0), -1)
                cv2.putText(c, t, (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.3, PEAK, 3)
        cv2.rectangle(c, (0, sy), (w, h), (0, 0, 0), -1)
        pts = [(int(x * w / total), int(sy + sh * (1 - curve[x])))
               for x in range(0, total, max(1, total // w))]
        for a, b2 in zip(pts, pts[1:]):
            cv2.line(c, a, b2, (220, 220, 220), 2)
        cv2.line(c, (0, int(sy + sh * (1 - args.threshold))), (w, int(sy + sh * (1 - args.threshold))),
                 (120, 120, 120), 1)
        for t in ref:
            cv2.line(c, (int(t * fps * w / total), sy), (int(t * fps * w / total), h), KIN, 2)
        for pt in ptimes:
            cv2.line(c, (int(pt * fps * w / total), sy), (int(pt * fps * w / total), h), PEAK, 2)
        cv2.line(c, (int(i * w / total), sy), (int(i * w / total), h), (255, 255, 255), 1)
        cv2.rectangle(c, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(c, f"t={i / fps:6.2f}s   P(shot)={curve[i]:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for j, (txt, col) in enumerate([("release model peak (1.5s window)", PEAK),
                                        ("kinematic release (reference)", KIN),
                                        ("white curve = P(shot)", (220, 220, 220))]):
            cv2.putText(c, txt, (20 + j * 480, h - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        writer.write(c)
    writer.release()
    print(f"wrote {args.render}")


if __name__ == "__main__":
    raise SystemExit(main())
