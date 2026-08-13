#!/usr/bin/env python3
"""Run ball tracking + possession + shot detection over a video and render the result.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/run_full_pipeline.py \
        --video videos/finals2025.mp4 --output outputs/full_pipeline.mp4

The overlay distinguishes what was measured from what was inferred, because those
carry very different confidence:

  GREEN box     ball found by the detector
  MAGENTA box   ball position filled in by the tracker (no detection this frame)
  CYAN box      the player currently holding the ball
  RED banner    a shot detected in the window covering this frame

The MPS fallback is required: SlowFast uses max_pool3d_with_indices, which has no
Metal kernel.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from bed.common.detections import Detection
from bed.common.video_io import VideoReader

BALL_DETECTED = (0, 255, 0)
BALL_TRACKED = (255, 0, 255)
POSSESSOR = (255, 255, 0)
SHOT = (0, 0, 255)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2000)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--shot-threshold", type=float, default=0.5)
    ap.add_argument("--shot-stride-sec", type=float, default=0.5)
    ap.add_argument("--possession-window", type=float, default=0.2)
    ap.add_argument("--possession-lost-window", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=None, help="Output fps; defaults to source")
    ap.add_argument("--json", type=Path, default=None, help="Also write events as JSON")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    from bed.detection.ball import BallDetector
    from bed.detection.player import PlayerDetector
    from bed.possession.factory import select_strategy as select_possession
    from bed.possession.spans import spans_from_possessors
    from bed.shot_classification.slowfast import SlowFastShotClassifier
    from bed.tracking.pipeline import resolve_ball_track

    ball_detector = BallDetector(conf_threshold=args.conf)
    player_detector = PlayerDetector()

    print("1/5 detecting ball and players ...", flush=True)
    frames: List[np.ndarray] = []
    ball_candidates: List[List[Detection]] = []
    players_by_frame: List[List[Detection]] = []
    with VideoReader(args.video) as reader:
        src_fps = reader.fps
        for idx, frame in enumerate(reader.frames()):
            if idx >= args.end:
                break
            if idx < args.start:
                continue
            frames.append(frame)
            i = len(frames) - 1
            ball_candidates.append(ball_detector.detect(frame, frame_idx=i))
            players_by_frame.append(player_detector.detect_players(frame, frame_idx=i))
    print(f"    {len(frames)} frames", flush=True)

    print("2/5 resolving ball track (raw + SAMURAI) ...", flush=True)
    ball_track = resolve_ball_track(ball_candidates, video_path=str(args.video))
    detected = {i for i, c in enumerate(ball_candidates) if c}
    filled = {i for i, d in enumerate(ball_track) if d is not None} - detected
    print(f"    ball in {sum(1 for d in ball_track if d):d}/{len(frames)} frames "
          f"({len(filled)} filled by tracker)", flush=True)

    print("3/5 tracking possession ...", flush=True)
    tracker = select_possession("bbox_state_machine", fps=src_fps,
                                possession_window=args.possession_window,
                                possession_lost_window=args.possession_lost_window)
    possessors = [tracker.update(b, p) for b, p in zip(ball_track, players_by_frame)]
    spans = spans_from_possessors(possessors)
    print(f"    {len(spans)} possession span(s)", flush=True)

    print("4/5 detecting shots (SlowFast) ...", flush=True)
    classifier = SlowFastShotClassifier()
    windows = classifier.classify_windows(frames, ball_track, fps=src_fps,
                                          stride_sec=args.shot_stride_sec,
                                          threshold=args.shot_threshold)
    shot_windows = [w for w in windows if w.is_shot]
    # a frame is "in a shot" if any positive window covers it
    shot_frames = set()
    for w in shot_windows:
        shot_frames.update(range(w.start_frame, w.end_frame + 1))
    print(f"    {len(shot_windows)}/{len(windows)} windows positive, "
          f"{len(shot_frames)} frames inside a detected shot", flush=True)

    print("5/5 rendering ...", flush=True)
    height, width = frames[0].shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps or src_fps, (width, height))

    for i, frame in enumerate(frames):
        canvas = frame.copy()
        in_shot = i in shot_frames

        if in_shot:
            cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), SHOT, 16)

        possessor = possessors[i]
        if possessor is not None:
            x1, y1, x2, y2 = (int(v) for v in possessor.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), POSSESSOR, 3)
            cv2.putText(canvas, "POSSESSOR", (x1, max(24, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, POSSESSOR, 2)

        det = ball_track[i]
        if det is not None:
            colour = BALL_TRACKED if i in filled else BALL_DETECTED
            cx, cy = (int(v) for v in det.center)
            cv2.circle(canvas, (cx, cy), 34, colour, 3)
            cv2.putText(canvas, "TRACKER" if i in filled else "BALL", (cx + 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

        cv2.rectangle(canvas, (0, 0), (width, 96), (0, 0, 0), -1)
        cv2.putText(canvas, f"frame {args.start + i}", (20, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if in_shot:
            cv2.putText(canvas, "SHOT DETECTED", (220, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, SHOT, 3)
        for j, (text, colour) in enumerate([("ball detected", BALL_DETECTED),
                                            ("ball tracked", BALL_TRACKED),
                                            ("possessor", POSSESSOR),
                                            ("shot", SHOT)]):
            cv2.putText(canvas, text, (20 + j * 300, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)
        writer.write(canvas)
    writer.release()
    print(f"    wrote {args.output}", flush=True)

    if args.json:
        payload = {
            "video": str(args.video),
            "frames": len(frames),
            "ball_frames": sum(1 for d in ball_track if d is not None),
            "ball_filled_by_tracker": len(filled),
            "possession_spans": [s.to_dict(fps=src_fps) for s in spans],
            "shot_windows": [vars(w) for w in shot_windows],
        }
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"    wrote {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
