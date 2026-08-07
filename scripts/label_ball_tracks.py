#!/usr/bin/env python3
"""Click-to-correct ball labeling tool, seeded with detector output.

Produces the ground-truth ball trajectories the repo lacks, so tracking can be
measured instead of assumed.

    python3 scripts/label_ball_tracks.py --video videos/finals2025_25s.mp4 \
        --output data/ground_truth/finals2025.jsonl

It pre-runs the ball detector and seeds each frame with its best detection, so most
frames only need a keypress to confirm. At ~0.9 precision you should be correcting
roughly a quarter of frames rather than labeling all of them from scratch.

Controls
--------
  left click   place the ball centre here (marks the frame visible) and advance
  SPACE / →    accept the seeded position and advance
  a            mark the ball NOT visible in this frame, and advance
                 -- use this for occluded/off-screen frames. It is not a failure
                    for the tracker to report nothing here, and the metrics rely
                    on the distinction.
  ←            go back one frame
  u            undo the current frame's label
  s            save now (also saves on quit)
  q            save and quit
  [ / ]        shrink / grow the recorded ball radius (sets the metric tolerance)

Progress is written on save and on quit, and re-running reloads what's already
labeled, so you can stop and resume freely.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from bed.common.video_io import VideoReader
from bed.evaluation.ball_tracks import BallAnnotation, read_annotations, write_annotations

WINDOW = "label ball  |  click=set  space=accept  a=absent  <-/->=nav  u=undo  s=save  q=quit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Ground-truth JSONL path")
    parser.add_argument("--start", type=int, default=0, help="First frame to label")
    parser.add_argument("--max-frames", type=int, default=500, help="How many frames to label")
    parser.add_argument("--stride", type=int, default=1, help="Label every Nth frame")
    parser.add_argument("--radius", type=float, default=12.0, help="Initial ball radius in px")
    parser.add_argument("--no-seed", action="store_true", help="Skip detector pre-seeding")
    parser.add_argument("--display-width", type=int, default=1600, help="Window width; labels stay in full-res coords")
    return parser.parse_args()


def seed_detections(frames: List[np.ndarray], offsets: List[int]) -> Dict[int, tuple]:
    """Pre-run the ball detector so most frames only need confirming."""
    from bed.detection.ball import BallDetector

    detector = BallDetector()  # untiled by default -- ~0.9 precision on the test set
    seeds: Dict[int, tuple] = {}
    for position, frame in enumerate(frames):
        best = detector.detect_best(frame, frame_idx=offsets[position])
        if best is not None:
            cx, cy = best.center
            seeds[offsets[position]] = (cx, cy, max(4.0, (best.x2 - best.x1) / 2))
        if position % 50 == 0:
            print(f"  seeding {position}/{len(frames)}...", flush=True)
    return seeds


def draw(frame: np.ndarray, annotation: Optional[BallAnnotation], seed, index: int,
         total: int, frame_idx: int, radius: float, labeled: int) -> np.ndarray:
    vis = frame.copy()

    if seed is not None and (annotation is None):
        cv2.circle(vis, (int(seed[0]), int(seed[1])), int(seed[2]), (0, 200, 255), 2)
        cv2.putText(vis, "detector seed - SPACE to accept", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    if annotation is not None:
        if annotation.visible and annotation.center:
            cv2.circle(vis, (int(annotation.cx), int(annotation.cy)), int(annotation.radius or radius), (0, 255, 0), 2)
            cv2.drawMarker(vis, (int(annotation.cx), int(annotation.cy)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            status, colour = "LABELED: visible", (0, 255, 0)
        else:
            status, colour = "LABELED: not visible", (0, 165, 255)
    else:
        status, colour = "unlabeled", (200, 200, 200)

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(vis, f"frame {frame_idx}   [{index + 1}/{total}]   {status}   labeled {labeled}/{total}   r={radius:.0f}",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return vis


def main() -> int:
    args = parse_args()

    print(f"loading frames from {args.video} ...")
    frames, offsets = [], []
    with VideoReader(args.video) as reader:
        for idx, frame in enumerate(reader.frames()):
            if idx < args.start:
                continue
            if (idx - args.start) % args.stride:
                continue
            frames.append(frame)
            offsets.append(idx)
            if len(frames) >= args.max_frames:
                break
    if not frames:
        print("no frames loaded")
        return 1
    print(f"loaded {len(frames)} frames ({offsets[0]}..{offsets[-1]})")

    seeds: Dict[int, tuple] = {}
    if not args.no_seed:
        print("pre-seeding with the ball detector ...")
        seeds = seed_detections(frames, offsets)
        print(f"seeded {len(seeds)}/{len(frames)} frames")

    existing: Dict[int, BallAnnotation] = {}
    if args.output.exists():
        existing = {a.frame: a for a in read_annotations(args.output)}
        print(f"resuming: {len(existing)} frames already labeled")

    radius = args.radius
    index = 0
    click: Dict[str, Optional[tuple]] = {"pos": None}
    scale = min(1.0, args.display_width / frames[0].shape[1])

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["pos"] = (x / scale, y / scale)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)

    def save():
        write_annotations(list(existing.values()), args.output)
        print(f"saved {len(existing)} annotations -> {args.output}")

    while True:
        frame_idx = offsets[index]
        canvas = draw(frames[index], existing.get(frame_idx), seeds.get(frame_idx),
                      index, len(frames), frame_idx, radius, len(existing))
        if scale < 1.0:
            canvas = cv2.resize(canvas, None, fx=scale, fy=scale)
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(20) & 0xFF

        if click["pos"] is not None:
            cx, cy = click["pos"]
            existing[frame_idx] = BallAnnotation(frame=frame_idx, visible=True, cx=cx, cy=cy, radius=radius)
            click["pos"] = None
            index = min(index + 1, len(frames) - 1)
            continue

        if key in (ord("q"), 27):
            save()
            break
        elif key == ord("s"):
            save()
        elif key in (ord(" "), 83, ord("d")):          # accept seed / advance
            if frame_idx not in existing:
                seed = seeds.get(frame_idx)
                if seed is not None:
                    existing[frame_idx] = BallAnnotation(
                        frame=frame_idx, visible=True, cx=seed[0], cy=seed[1], radius=seed[2])
                else:
                    # no seed and no click: the detector saw nothing, so absent is
                    # the natural reading -- but record it explicitly, never implicitly
                    existing[frame_idx] = BallAnnotation(frame=frame_idx, visible=False)
            index = min(index + 1, len(frames) - 1)
        elif key == ord("a"):
            existing[frame_idx] = BallAnnotation(frame=frame_idx, visible=False)
            index = min(index + 1, len(frames) - 1)
        elif key in (81, ord("A")):                    # left arrow
            index = max(index - 1, 0)
        elif key == ord("u"):
            existing.pop(frame_idx, None)
        elif key == ord("["):
            radius = max(2.0, radius - 2)
        elif key == ord("]"):
            radius += 2

    cv2.destroyAllWindows()
    labeled = len(existing)
    visible = sum(1 for a in existing.values() if a.visible)
    print(f"\ndone: {labeled} frames labeled ({visible} visible, {labeled - visible} not visible)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
