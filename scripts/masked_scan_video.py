#!/usr/bin/env python3
"""Scan a whole video with a fixed masked template: detection and timing in one pass.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/masked_scan_video.py --render out.mp4

The template is the model's normal 5 s / 32-frame window with only the **middle 2 s
visible** and 1.5 s masked on each side. It slides across the entire video at a fixed
stride; each position yields one P(shot), timestamped at the centre of the visible span.
Peaks in that single curve are shots -- detection and timing from the same number, with no
prior detection stage.

Why this could beat the two-stage pipeline: an unmasked 5 s window fires whenever a shot
falls anywhere inside it, so its response is a ~5 s plateau and its argmax cannot localise
(measured: the release plateau is flat, which is why release timing needed ball
kinematics). Masking to 2 s should narrow the response to roughly the visible span, making
peaks sharp enough to time.

The masked template was validated as a *classifier* first: on labelled clips a 2 s visible
span reaches AUC 0.990 against 0.992 unmasked, so hiding 60% of the window costs almost
nothing and the model really is keying on a ~2 s moment.

Note this path still consumes ball-centered crops, so it depends on the ball track -- the
masking changes what the model sees in time, not where it looks in space.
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
    ap.add_argument("--reference", type=Path, default=Path("outputs/pipeline_final.json"),
                    help="Pipeline output, used only to compare against the kinematic shots")
    ap.add_argument("--window-sec", type=float, default=5.0)
    ap.add_argument("--visible-sec", type=float, default=2.0)
    ap.add_argument("--stride-sec", type=float, default=0.5)
    ap.add_argument("--fill", type=str, default="black")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-separation-sec", type=float, default=2.0)
    ap.add_argument("--prominence", type=float, default=0.15,
                    help="A peak must rise this far above the lower of its two flanks")
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/masked_scan.json"))
    return ap.parse_args()


def find_peaks(times, probs, threshold, min_sep, prominence):
    """Local maxima above `threshold`, with a prominence test and greedy separation."""
    p = np.asarray(probs)
    candidates = []
    for i in range(len(p)):
        if p[i] < threshold:
            continue
        left = p[max(0, i - 4):i]
        right = p[i + 1:i + 5]
        if left.size and p[i] < left.max():
            continue
        if right.size and p[i] < right.max():
            continue
        # prominence against the lower flank, so a step is not mistaken for a peak
        base = max(left.min() if left.size else 0.0, right.min() if right.size else 0.0)
        if p[i] - base < prominence:
            continue
        candidates.append(i)

    kept = []
    for i in sorted(candidates, key=lambda j: -p[j]):
        if all(abs(times[i] - times[j]) >= min_sep for j in kept):
            kept.append(i)
    return sorted(kept)


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.registry import ModelRegistry
    from bed.common.video_io import VideoReader
    from bed.data_prep.embeddings import crop_ball_context
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.shot_classification.attribution import _black_like
    from bed.training.train_video_clip import build_model

    args = parse_args()
    frames = []
    with VideoReader(args.video) as reader:
        fps = reader.fps
        for i, frame in enumerate(reader.frames()):
            if i >= args.end:
                break
            frames.append(frame)
    track = [None] * len(frames)
    for det in read_jsonl(CACHE / "ball_track.jsonl"):
        if 0 <= det.frame < len(frames):
            track[det.frame] = det

    device = torch.device(resolve_device(None))
    entry = ModelRegistry().get("shot_classification", "slowfast")
    checkpoint = torch.load(entry.path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {}) or {}
    num_frames, resize = config.get("num_frames", 32), config.get("resize", 112)
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device).eval()

    span = int(args.window_sec * fps)
    stride = max(1, int(args.stride_sec * fps))
    visible = max(1, int(round(args.visible_sec * num_frames / args.window_sec)))
    lo_sample = (num_frames - visible) // 2
    hi_sample = lo_sample + visible
    print(f"template: {args.window_sec}s window, middle {args.visible_sec}s visible "
          f"(samples {lo_sample}-{hi_sample - 1} of {num_frames}), fill={args.fill}")
    print(f"scanning {len(frames)} frames at {args.stride_sec}s stride\n", flush=True)

    centres = list(range(span // 2, len(frames) - span // 2, stride))
    variants, times = [], []
    for centre in centres:
        start = centre - span // 2
        idx = [int(np.clip(round(v), 0, len(frames) - 1))
               for v in np.linspace(start, start + span - 1, num_frames)]
        last, crops = None, []
        for i in idx:
            if track[i] is not None:
                last = track[i]
            crops.append(crop_ball_context(frames[i], last, out_size=resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        x = ((x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD)
        masked = x.clone()
        black = _black_like(x)
        masked[:lo_sample] = black
        masked[hi_sample:] = black
        variants.append(masked)
        times.append(centre / fps)

    probs = []
    with torch.no_grad():
        for i in range(0, len(variants), args.batch):
            batch = torch.stack(variants[i:i + args.batch]).to(device)
            probs.extend(float(v) for v in torch.softmax(model(batch), dim=1)[:, 1].cpu())
            if (i // args.batch) % 5 == 0:
                print(f"  {min(i + args.batch, len(variants))}/{len(variants)}", flush=True)

    probs = np.array(probs)
    peaks = find_peaks(times, probs, args.threshold, args.min_separation_sec, args.prominence)
    print(f"\ncurve: min {probs.min():.2f}  median {np.median(probs):.2f}  max {probs.max():.2f}"
          f"  fraction above {args.threshold}: {(probs >= args.threshold).mean():.2f}")
    print(f"{len(peaks)} peaks detected\n")

    reference = []
    if args.reference.exists():
        ref = json.loads(args.reference.read_text())
        reference = [(s["release_time"], s["window_end_frame"] / ref["fps"]) for s in ref["shots"]]

    print(f"{'peak':>8}{'prob':>7}   nearest kinematic shot")
    for i in peaks:
        if reference:
            rel, arr = min(reference, key=lambda r: abs(r[0] - times[i]))
            print(f"{times[i]:>7.2f}s{probs[i]:>7.2f}   release {rel:6.2f}s "
                  f"(d={times[i] - rel:+.2f}s)  arrival {arr:6.2f}s (d={times[i] - arr:+.2f}s)")
        else:
            print(f"{times[i]:>7.2f}s{probs[i]:>7.2f}")

    if reference:
        matched = 0
        for rel, _arr in reference:
            if any(abs(times[i] - rel) <= 2.0 for i in peaks):
                matched += 1
        print(f"\nrecovered {matched}/{len(reference)} kinematic shots within 2.0s")
        print(f"extra peaks: {max(0, len(peaks) - matched)}")
        deltas = []
        for rel, _arr in reference:
            near = [abs(times[i] - rel) for i in peaks if abs(times[i] - rel) <= 2.0]
            if near:
                deltas.append(min(near))
        if deltas:
            print(f"timing vs kinematic release on matched shots: mean {np.mean(deltas):.2f}s")

    args.out.write_text(json.dumps({
        "times": [round(t, 3) for t in times], "probs": [round(float(p), 4) for p in probs],
        "peaks": [{"time": round(times[i], 3), "prob": round(float(probs[i]), 4)} for i in peaks],
        "visible_sec": args.visible_sec, "window_sec": args.window_sec,
    }, indent=1))
    print(f"\nwrote {args.out}")

    if args.render:
        render(args, frames, track, times, probs, peaks, reference, fps)
    return 0


PEAK = (255, 120, 255)
KINEMATIC = (0, 165, 255)
BALL = (0, 255, 0)


def render(args, frames, track, times, probs, peaks, reference, fps):
    import cv2

    height, width = frames[0].shape[:2]
    args.render.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    total = len(frames)
    strip_y, strip_h = height - 110, 90
    peak_times = [times[i] for i in peaks]
    flash = int(0.5 * fps)
    curve = np.interp(np.arange(total) / fps, times, probs)

    for i, frame in enumerate(frames):
        canvas = frame.copy()
        det = track[i]
        if det is not None:
            cx, cy = (int(v) for v in det.center)
            cv2.circle(canvas, (cx, cy), 30, BALL, 3)

        for pt in peak_times:
            if 0 <= i - int(pt * fps) < flash:
                cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), PEAK, 6)
                text = f"SHOT (masked scan)  t={pt:.2f}s"
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
                cv2.rectangle(canvas, (52, 150 - th - 10), (60 + tw + 8, 150 + base + 10), (0, 0, 0), -1)
                cv2.putText(canvas, text, (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.3, PEAK, 3)

        cv2.rectangle(canvas, (0, strip_y), (width, height), (0, 0, 0), -1)
        pts = [(int(x * width / total), int(strip_y + strip_h * (1 - curve[x])))
               for x in range(0, total, max(1, total // width))]
        for a, b in zip(pts, pts[1:]):
            cv2.line(canvas, a, b, (220, 220, 220), 2)
        cv2.line(canvas, (0, int(strip_y + strip_h * (1 - args.threshold))),
                 (width, int(strip_y + strip_h * (1 - args.threshold))), (120, 120, 120), 1)
        for rel, _arr in reference:
            x = int(rel * fps * width / total)
            cv2.line(canvas, (x, strip_y), (x, height), KINEMATIC, 2)
        for pt in peak_times:
            x = int(pt * fps * width / total)
            cv2.line(canvas, (x, strip_y), (x, height), PEAK, 2)
        cv2.line(canvas, (int(i * width / total), strip_y), (int(i * width / total), height),
                 (255, 255, 255), 1)

        cv2.rectangle(canvas, (0, 0), (width, 60), (0, 0, 0), -1)
        cv2.putText(canvas, f"t={i / fps:6.2f}s   P(shot)={curve[i]:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for j, (text, colour) in enumerate([
                (f"masked scan peak ({args.visible_sec:.0f}s visible)", PEAK),
                ("kinematic release (reference)", KINEMATIC),
                ("white curve = P(shot) of the masked template", (220, 220, 220))]):
            cv2.putText(canvas, text, (20 + j * 520, height - 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        writer.write(canvas)
    writer.release()
    print(f"wrote {args.render}")


if __name__ == "__main__":
    raise SystemExit(main())
