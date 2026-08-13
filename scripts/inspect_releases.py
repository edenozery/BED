#!/usr/bin/env python3
"""Contact sheets around each detected release, for checking timing by eye.

    python3 scripts/inspect_releases.py --events outputs/shot_releases.json \
        --video videos/finals2025.mp4 --out outputs/release_sheets

There is no labelled release-frame ground truth in this repo, so the kinematic
localiser cannot be scored. This is the stand-in: one PNG per event showing frames
at fixed offsets around the predicted release, cropped to the ball. If the timing is
right the ball should be in or leaving the shooter's hands in the centre panel and
clearly airborne to its right.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

OFFSETS = (-15, -10, -5, 0, 5, 10, 15)
PANEL = 320


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crop", type=int, default=700, help="Source-pixel crop around the ball")
    ap.add_argument("--track", type=Path, default=None,
                    help="ball_track.jsonl; centres each panel on the ball if given")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--full-frame", action="store_true",
                    help="Show whole frames with the ball ringed instead of crops")
    ap.add_argument("--offsets", type=str, default=None,
                    help="Comma-separated frame offsets, e.g. '-20,0,20,40,60'. A wide "
                         "span is needed to see a whole shot arc; +/-15 only shows the "
                         "release itself and can look identical to a dribble.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    offsets = tuple(int(v) for v in args.offsets.split(",")) if args.offsets else OFFSETS
    payload = json.loads(args.events.read_text())
    events = payload["shots"][:args.limit]
    if not events:
        print("no events to inspect")
        return 0

    centres = {}
    if args.track and args.track.exists():
        from bed.common.detections import read_jsonl
        centres = {d.frame: d.center for d in read_jsonl(args.track)}

    wanted = {e["release_frame"] + off for e in events for off in offsets}
    cap = cv2.VideoCapture(str(args.video))
    grabbed: dict = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            grabbed[idx] = frame
        idx += 1
        if idx > max(wanted) + 1:
            break
    cap.release()

    args.out.mkdir(parents=True, exist_ok=True)
    for n, event in enumerate(events, 1):
        release = event["release_frame"]
        panels = []
        for off in offsets:
            frame = grabbed.get(release + off)
            if frame is None:
                panels.append(np.zeros((PANEL, PANEL, 3), np.uint8))
                continue
            h, w = frame.shape[:2]
            centre = centres.get(release + off)
            if args.full_frame:
                # Whole frame with the ball ringed. Ball-centred crops clip at the image
                # edges, which silently re-centres the panel and once made a genuine
                # high-arc shot look like a mid-court dribble. The full frame cannot lie
                # about where the ball is.
                panel = cv2.resize(frame, (PANEL, PANEL))
                if centre is not None:
                    cv2.circle(panel, (int(centre[0] * PANEL / w), int(centre[1] * PANEL / h)),
                               10, (0, 165, 255), 2)
            else:
                cx, cy = centre or centres.get(release, (w / 2, h / 2))
                half = args.crop // 2
                x1 = int(np.clip(cx - half, 0, max(0, w - args.crop)))
                y1 = int(np.clip(cy - half, 0, max(0, h - args.crop)))
                panel = cv2.resize(frame[y1:y1 + args.crop, x1:x1 + args.crop], (PANEL, PANEL))
            colour = (0, 165, 255) if off == 0 else (180, 180, 180)
            cv2.rectangle(panel, (0, 0), (PANEL - 1, PANEL - 1), colour, 3 if off == 0 else 1)
            cv2.putText(panel, f"{off:+d}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
            panels.append(panel)

        sheet = np.hstack(panels)
        header = np.zeros((44, sheet.shape[1], 3), np.uint8)
        cv2.putText(header, f"shot #{n}  frame {release}  t={event['release_time']:.2f}s  "
                            f"{event['evidence']}  p={event['confidence']:.2f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        path = args.out / f"shot_{n:02d}_f{release}.png"
        cv2.imwrite(str(path), np.vstack([header, sheet]))
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
