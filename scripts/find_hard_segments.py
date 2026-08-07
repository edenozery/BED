#!/usr/bin/env python3
"""Find the video segments worth labeling, ranked by how hard they look.

Labeling uniformly wastes effort: on easy footage every tracking strategy agrees,
so those frames can't tell them apart. The first 30 hand-labeled frames scored
0.933 for raw detections and 0.967 for the best tracker -- one frame of difference,
because nothing hard happened in them. Trackers exist for occlusions, ambiguity and
cuts, so that's what a useful evaluation set has to contain.

    python3 scripts/find_hard_segments.py --video videos/finals2025.mp4 --top 8

Prints ranked segments and the exact `label_ball_tracks.py` command for each.

Difficulty signals (all cheap, all derived from the detector -- no labels needed):

  gaps        runs of frames with no detection at all -- occlusion or the ball
              leaving frame. The tracker has to decide whether to bridge them.
  ambiguity   frames with several competing candidates, where the tracker's
              association logic is what picks the right one.
  jumps       large frame-to-frame movement of the best detection, which is either
              genuine fast motion or a switch to the wrong object.
  low_conf    weak detections, where a tracker leaning on confidence may be misled.
  cuts        scene cuts, where any motion-based tracker must reset rather than
              bridge across a discontinuity.

This ranks *apparent* difficulty from the detector's own behaviour, so it is biased
toward what the detector finds confusing. It cannot surface frames where the
detector is confidently wrong -- those need a human eye.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from bed.common.video_io import VideoReader


@dataclass
class Segment:
    start: int
    end: int
    score: float
    gaps: int
    ambiguity: int
    jumps: int
    low_conf: int
    cuts: int

    def describe(self) -> str:
        parts = []
        if self.gaps:
            parts.append(f"{self.gaps} missing")
        if self.ambiguity:
            parts.append(f"{self.ambiguity} ambiguous")
        if self.jumps:
            parts.append(f"{self.jumps} jumps")
        if self.low_conf:
            parts.append(f"{self.low_conf} weak")
        if self.cuts:
            parts.append(f"{self.cuts} cuts")
        return ", ".join(parts) if parts else "clean"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--segment-frames", type=int, default=100, help="Frames per candidate segment")
    parser.add_argument("--top", type=int, default=8, help="How many segments to report")
    parser.add_argument("--max-frames", type=int, default=3000, help="Scan at most this many frames")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--jump-px", type=float, default=120.0, help="Movement counted as a jump")
    parser.add_argument("--low-conf", type=float, default=0.40)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON of the ranking")
    parser.add_argument("--skip-cuts", action="store_true", help="Skip scene-cut detection (faster)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from bed.detection.ball import BallDetector

    detector = BallDetector(conf_threshold=args.conf)
    per_frame: List[list] = []
    with VideoReader(args.video) as reader:
        for idx, frame in enumerate(reader.frames()):
            if idx >= args.max_frames:
                break
            per_frame.append(detector.detect(frame, frame_idx=idx))
            if idx and idx % 300 == 0:
                print(f"  scanned {idx} frames...", flush=True)
    total = len(per_frame)
    print(f"scanned {total} frames\n")

    cut_frames = set()
    if not args.skip_cuts:
        from bed.tracking.cut_detector import detect_cuts

        try:
            cut_frames = {c for c in detect_cuts(str(args.video)) if c < total}
            print(f"scene cuts: {sorted(cut_frames) if cut_frames else 'none'}\n")
        except Exception as exc:  # noqa: BLE001 - cuts are a bonus signal, not required
            print(f"(cut detection skipped: {exc})\n")

    best = [max(c, key=lambda d: d.conf) if c else None for c in per_frame]

    segments: List[Segment] = []
    for start in range(0, total, args.segment_frames):
        end = min(start + args.segment_frames, total) - 1
        if end <= start:
            continue
        window = range(start, end + 1)

        gaps = sum(1 for i in window if best[i] is None)
        ambiguity = sum(1 for i in window if len(per_frame[i]) > 1)
        low_conf = sum(1 for i in window if best[i] is not None and best[i].conf < args.low_conf)
        cuts = sum(1 for c in cut_frames if start <= c <= end)

        jumps = 0
        previous = None
        for i in window:
            if best[i] is None:
                continue
            if previous is not None:
                if float(np.hypot(best[i].center[0] - previous[0], best[i].center[1] - previous[1])) > args.jump_px:
                    jumps += 1
            previous = best[i].center

        # weights reflect how much each signal separates trackers: cuts and
        # ambiguity are where association logic actually differs, while a long
        # all-missing stretch is mostly unlabelable rather than informative
        n = end - start + 1
        gap_fraction = gaps / n
        score = (
            3.0 * cuts
            + 2.0 * (ambiguity / n) * 10
            + 1.5 * (jumps / n) * 10
            + 1.0 * (low_conf / n) * 10
            + (6.0 * gap_fraction if gap_fraction < 0.7 else 0.0)  # all-empty is useless
        )
        segments.append(Segment(start, end, score, gaps, ambiguity, jumps, low_conf, cuts))

    segments.sort(key=lambda s: -s.score)
    print(f"{'rank':>4}  {'frames':<14} {'score':>6}  signals")
    print("-" * 72)
    for rank, seg in enumerate(segments[: args.top], 1):
        print(f"{rank:>4}  {seg.start}-{seg.end:<9} {seg.score:>6.2f}  {seg.describe()}")

    print("\nsuggested labeling commands (hardest first):\n")
    for seg in segments[: args.top]:
        print(f"  python3 scripts/label_ball_tracks.py --video {args.video} \\")
        print(f"      --output data/ground_truth/{args.video.stem}.jsonl \\")
        print(f"      --start {seg.start} --max-frames {seg.end - seg.start + 1}")
        print()

    if args.output:
        import json

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps([vars(s) for s in segments], indent=2))
        print(f"ranking -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
