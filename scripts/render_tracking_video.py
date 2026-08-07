#!/usr/bin/env python3
"""Render a video showing where the ball comes from, frame by frame.

Makes visible what the metrics only summarize: which frames the detector found on
its own, and which the gap-filler invented. Those are very different kinds of
"the ball is here", and they are indistinguishable in the output JSON.

    python3 scripts/render_tracking_video.py \
        --video videos/finals2025.mp4 \
        --config "bytetrack+samurai" \
        --output outputs/tracking_bytetrack_samurai.mp4 \
        --start 900 --end 1000

Colour code (drawn on every frame, with a legend):

  GREEN    raw YOLO detection -- the detector found the ball itself
  MAGENTA  filled by the gap-bridger -- SAMURAI or interpolation invented this
           position because the detector found nothing
  YELLOW   hand-labeled ground truth, when --annotations is passed
  RED tint frames the ground truth marks as "ball not visible" -- any box drawn
           here is a false positive, which is the stack's main unsolved defect

The magenta frames are the interesting ones: that is precisely where tracking is
doing work, and where it can silently be wrong.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from bed.common.detections import Detection
from bed.common.video_io import VideoReader
from bed.tracking.factory import select_strategy
from bed.tracking.interpolation import interpolate_gaps

RAW_COLOR = (0, 255, 0)        # green  - detector found it
FILL_COLOR = (255, 0, 255)     # magenta - gap-filler invented it
GT_COLOR = (0, 255, 255)       # yellow - ground truth
ABSENT_TINT = (0, 0, 90)       # red tint - ball genuinely absent

CONFIGS = {
    "raw": ("raw detections only", None, None),
    "raw+interp": ("raw + linear interpolation", None, "interp"),
    "raw+samurai": ("raw + SAMURAI bridging", None, "samurai"),
    "bytetrack+interp": ("bytetrack + linear interpolation", "bytetrack", "interp"),
    "bytetrack+samurai": ("bytetrack + SAMURAI bridging", "bytetrack", "samurai"),
    "offline_dp+samurai": ("offline_dp + SAMURAI bridging", "offline_dp", "samurai"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", default="bytetrack+samurai", choices=sorted(CONFIGS))
    parser.add_argument("--annotations", type=Path, default=None, help="Overlay ground truth if given")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=400)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--max-gap", type=int, default=25)
    parser.add_argument("--fps", type=float, default=10.0, help="Output fps; slower than source is easier to watch")
    return parser.parse_args()


def build_trajectory(candidates, strategy: Optional[str], filler: Optional[str],
                     video: Path, max_gap: int):
    """Returns (per-frame detections, set of frames that were filled rather than detected)."""
    if strategy is None:
        resolved = [max(c, key=lambda d: d.conf) if c else None for c in candidates]
    else:
        resolved = select_strategy(strategy).track(candidates)

    before = {i for i, d in enumerate(resolved) if d is not None}

    if filler == "interp":
        resolved = interpolate_gaps(resolved, max_gap=max_gap)
    elif filler == "samurai":
        from bed.tracking.samurai_bridge import bridge_gaps_with_samurai

        resolved = bridge_gaps_with_samurai(resolved, str(video), max_gap=max_gap)

    filled = {i for i, d in enumerate(resolved) if d is not None} - before
    return resolved, filled


def main() -> int:
    args = parse_args()
    label, strategy, filler = CONFIGS[args.config]

    from bed.detection.ball import BallDetector

    detector = BallDetector(conf_threshold=args.conf)
    candidates: List[List[Detection]] = []
    frames: Dict[int, np.ndarray] = {}
    with VideoReader(args.video) as reader:
        for idx, frame in enumerate(reader.frames()):
            if idx > args.end:
                break
            candidates.append(detector.detect(frame, frame_idx=idx))
            if idx >= args.start:
                frames[idx] = frame
    print(f"detected over {len(candidates)} frames")

    resolved, filled = build_trajectory(candidates, strategy, filler, args.video, args.max_gap)
    print(f"{label}: {sum(1 for d in resolved if d is not None)} frames with a ball, "
          f"{len(filled)} of them filled by the tracker")

    truth = {}
    if args.annotations:
        from bed.evaluation.ball_tracks import read_annotations

        truth = {a.frame: a for a in read_annotations(args.annotations)}

    first = frames[min(frames)]
    height, width = first.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))

    for idx in sorted(frames):
        canvas = frames[idx].copy()
        annotation = truth.get(idx)

        # tint frames where the ball is genuinely gone -- any box here is a false positive
        if annotation is not None and not annotation.visible:
            overlay = canvas.copy()
            overlay[:] = ABSENT_TINT
            canvas = cv2.addWeighted(canvas, 0.75, overlay, 0.25, 0)

        if annotation is not None and annotation.visible and annotation.cx is not None:
            cv2.drawMarker(canvas, (int(annotation.cx), int(annotation.cy)), GT_COLOR,
                           cv2.MARKER_TILTED_CROSS, 26, 2)

        det = resolved[idx] if idx < len(resolved) else None
        if det is not None:
            is_filled = idx in filled
            colour = FILL_COLOR if is_filled else RAW_COLOR
            x1, y1, x2, y2 = (int(v) for v in det.bbox)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # A 32px ball on a 1080p frame is far too small to read at a glance, so
            # the state is signalled three ways: a whole-frame border, a large ring
            # with crosshairs pointing at the ball, and a zoomed inset.
            cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), colour, 18)
            cv2.circle(canvas, (cx, cy), 46, colour, 4)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                cv2.line(canvas, (cx + dx * 60, cy + dy * 60),
                         (cx + dx * 130, cy + dy * 130), colour, 3)
            cv2.rectangle(canvas, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), colour, 2)

            # zoomed inset of the ball region, bottom-right
            half = 90
            sx1, sy1 = max(0, cx - half), max(0, cy - half)
            sx2, sy2 = min(width, cx + half), min(height, cy + half)
            patch = frames[idx][sy1:sy2, sx1:sx2]
            if patch.size:
                zoom = cv2.resize(patch, (300, 300), interpolation=cv2.INTER_NEAREST)
                cv2.circle(zoom, (150, 150), int(46 * 300 / (2 * half)), colour, 3)
                canvas[height - 320:height - 20, width - 320:width - 20] = zoom
                cv2.rectangle(canvas, (width - 320, height - 320),
                              (width - 20, height - 20), colour, 5)

        # header: the current state in large type, since that is the whole point
        state_text = "no ball reported"
        state_colour = (170, 170, 170)
        if det is not None:
            state_text = "TRACKER FILLED (no detection)" if idx in filled else "YOLO DETECTED"
            state_colour = FILL_COLOR if idx in filled else RAW_COLOR

        cv2.rectangle(canvas, (0, 0), (width, 128), (0, 0, 0), -1)
        cv2.putText(canvas, state_text, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.7, state_colour, 4)
        suffix = "   [ground truth: BALL NOT VISIBLE]" if (annotation is not None and not annotation.visible) else ""
        cv2.putText(canvas, f"{label}   frame {idx}{suffix}", (24, 106),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

        writer.write(canvas)

    writer.release()
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
