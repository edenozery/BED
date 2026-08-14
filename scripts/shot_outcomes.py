#!/usr/bin/env python3
"""Made-vs-missed for every release the release model detects, with a rendered video.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/shot_outcomes.py --render outputs/shot_outcomes.mp4

Joins the two halves of the event pipeline that were built separately:

* **when** a shot happens -- `scripts/release_detect.py`, the curve of the 1.5 s release
  model, cut-aware, release stamped at the midpoint of each run.
* **whether it went in** -- `bed.shot_classification.outcome`, the rim-centered SlowFast
  made/missed model (`shot_outcome.slowfast_rim.v1`, test ROC-AUC 0.9350).

The outcome model is a whole-clip classifier with no timing supervision, so it is slid
past each release and the steepest point of its probability curve is taken as the moment
the ball resolved at the rim. That works because the model reads the *outcome* rather than
the flight: measured on held-out clips, made and missed separate by 0.003 while the
resolution is still outside the window and by 0.52 once it is inside. See `outcome.py`.

So each detected shot gets two timestamps -- the release, from the release model, and the
resolution, from the outcome model -- and they come from different models looking at
different crops (ball-centered vs rim-centered).

**This is not scored.** finals2025 has hand-labelled release frames but no made/missed
labels, so the outcome column here is unverified on this footage; 0.9350 was measured on
pre-cut clips. Treat the render as inspection, not evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CACHE = Path("outputs/cache/finals2025_0-2013_c0.1")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--releases", type=Path, default=Path("outputs/release_detect.json"),
                    help="Output of release_detect.py -- the detected releases to score")
    ap.add_argument("--rim", type=Path, default=CACHE / "rim_s5.json")
    ap.add_argument("--stride-sec", type=float, default=0.125,
                    help="Sliding stride for the outcome curve. The step resolves within "
                         "0.125 s, so a finer stride buys no timing precision.")
    ap.add_argument("--search-sec", type=float, default=4.0,
                    help="How far past the release to look for the resolution")
    ap.add_argument("--min-edge", type=float, default=0.10,
                    help="Below this the curve never moved away from neutral, meaning no "
                         "outcome entered the window -- the call is reported but flagged.")
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/shot_outcomes.json"))
    return ap.parse_args()


def main() -> int:
    from bed.common.video_io import VideoReader
    from bed.shot_classification.outcome import (NEUTRAL_PROB, ShotOutcomeClassifier,
                                                 rim_track_from_sparse)

    args = parse_args()
    releases = json.loads(args.releases.read_text())
    shots = [d["frame"] for d in releases["detections"]]
    truth = releases.get("true_releases") or []
    print(f"{len(shots)} detected releases: {shots}")

    frames = []
    with VideoReader(args.video) as reader:
        fps = reader.fps
        for i, frame in enumerate(reader.frames()):
            if i >= args.end:
                break
            frames.append(frame)
    print(f"{len(frames)} frames @ {fps:.2f} fps")

    rim_positions = json.loads(args.rim.read_text())
    rim = rim_track_from_sparse(rim_positions, len(frames))
    print(f"rim track from {len(rim_positions)} probed frames\n", flush=True)

    classifier = ShotOutcomeClassifier()
    print(f"{'release':>8}{'t':>8}   {'call':<7}{'p(made)':>9}{'resolved':>10}"
          f"{'flight':>8}{'edge':>7}   notes")
    outcomes, records = {}, []
    for frame in shots:
        outcome = classifier.classify_shot(frames, rim, frame, fps,
                                           search_sec=args.search_sec,
                                           stride_sec=args.stride_sec)
        if outcome is None:
            print(f"{frame:>8}{frame / fps:>7.2f}s   -- too close to the end of the video")
            continue
        outcomes[frame] = outcome
        flight = outcome.resolution_time - frame / fps
        notes = []
        if not outcome.timing_reliable:
            notes.append("timing contaminated by a previous play")
        if outcome.edge_strength < args.min_edge:
            notes.append("weak edge: no outcome entered the window")
        print(f"{frame:>8}{frame / fps:>7.2f}s   {'MADE' if outcome.made else 'MISSED':<7}"
              f"{outcome.probability:>9.3f}{outcome.resolution_time:>9.2f}s"
              f"{flight:>7.2f}s{outcome.edge_strength:>7.2f}   {'; '.join(notes)}")
        records.append({"release_frame": frame, "release_time": frame / fps,
                        "flight_sec": round(flight, 3),
                        "near_labelled_release": min((abs(frame - t) for t in truth),
                                                     default=None),
                        **outcome.to_dict()})

    made = sum(1 for o in outcomes.values() if o.made)
    print(f"\n{made} made / {len(outcomes) - made} missed over {len(outcomes)} shots")
    weak = [f for f, o in outcomes.items() if o.edge_strength < args.min_edge]
    if weak:
        print(f"weak edge (outcome never entered the window): {weak}")
    unreliable = [f for f, o in outcomes.items() if not o.timing_reliable]
    if unreliable:
        print(f"contaminated timing: {unreliable}")
    print("NOT SCORED: finals2025 has no made/missed ground truth.")

    args.out.write_text(json.dumps({"video": str(args.video), "fps": fps,
                                    "neutral_prob": NEUTRAL_PROB, "shots": records}, indent=1))
    print(f"wrote {args.out}")

    if args.render:
        render(args, frames, rim, outcomes, truth, fps)
    return 0


MADE = (80, 230, 80)
MISSED = (60, 60, 245)
RELEASE = (255, 120, 255)
TRUTH = (0, 255, 255)
RIM = (0, 200, 255)


def render(args, frames, rim, outcomes, truth, fps):
    """Video with, per shot: the release, the rim crop the model actually sees, the
    outcome curve, and the call at the moment it resolves."""
    import cv2

    h, w = frames[0].shape[:2]
    args.render.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total = len(frames)
    sy, sh = h - 190, 165
    hold = int(2.0 * fps)
    crop_px = int(round(320 * h / 720))

    # one lane per shot on the strip, drawn end to end across the video
    lanes = {}
    for f, o in outcomes.items():
        lanes[f] = list(zip(o.curve_frames, o.curve))

    for i, frame in enumerate(frames):
        c = frame.copy()

        # the rim box the crop is centred on -- what the outcome model looks at
        rx, ry = rim.at(i)
        half = crop_px // 2
        cv2.rectangle(c, (int(rx - half), int(ry - half)), (int(rx + half), int(ry + half)),
                      RIM, 2)

        for f, o in outcomes.items():
            colour = MADE if o.made else MISSED
            if 0 <= i - f < hold:                      # release moment
                cv2.rectangle(c, (0, 0), (w - 1, h - 1), RELEASE, 6)
                cv2.putText(c, f"RELEASE  frame {f}", (60, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, RELEASE, 3)
            if 0 <= i - o.resolution_frame < hold:     # resolution moment
                cv2.rectangle(c, (0, 0), (w - 1, h - 1), colour, 10)
                label = "MADE" if o.made else "MISSED"
                text = f"{label}   p={o.probability:.2f}"
                (tw, th), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 5)
                cv2.rectangle(c, (52, 240 - th - 14), (60 + tw + 12, 240 + b + 12), (0, 0, 0), -1)
                cv2.putText(c, text, (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.0, colour, 5)
                sub = f"released {(o.resolution_time - f / fps):.2f}s earlier (frame {f})"
                if not o.timing_reliable:
                    sub += "   [timing contaminated]"
                cv2.putText(c, sub, (62, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)

        # ---- strip: every shot's outcome curve, coloured by its call -----------------
        cv2.rectangle(c, (0, sy - 4), (w, h), (0, 0, 0), -1)
        for frac, lab in ((0.0, "0"), (1.0, "1")):
            y = int(sy + sh * (1 - frac))
            cv2.line(c, (34, y), (w, y), (55, 55, 55), 1)
            cv2.putText(c, lab, (6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        ny = int(sy + sh * (1 - 0.35))                 # the neutral level
        cv2.line(c, (34, ny), (w, ny), (90, 90, 90), 1)
        cv2.putText(c, "neutral 0.35", (w - 110, ny - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (120, 120, 120), 1)

        for t in truth:
            cv2.line(c, (int(t * w / total), sy), (int(t * w / total), h), TRUTH, 1)
        for f, pts in lanes.items():
            o = outcomes[f]
            colour = MADE if o.made else MISSED
            for (f0, p0), (f1, p1) in zip(pts, pts[1:]):
                cv2.line(c, (int(f0 * w / total), int(sy + sh * (1 - p0))),
                         (int(f1 * w / total), int(sy + sh * (1 - p1))), colour, 2)
            x = int(f * w / total)
            cv2.line(c, (x, sy), (x, sy + 20), RELEASE, 2)
            rxp = int(o.resolution_frame * w / total)
            cv2.line(c, (rxp, sy), (rxp, h), colour, 2)
            cv2.drawMarker(c, (rxp, sy + 10), colour, cv2.MARKER_TRIANGLE_DOWN, 12, 2)
        cv2.line(c, (int(i * w / total), sy), (int(i * w / total), h), (255, 255, 255), 1)

        cv2.rectangle(c, (0, 0), (w, 60), (0, 0, 0), -1)
        done = sum(1 for o in outcomes.values() if o.resolution_frame <= i)
        tally = f"{sum(1 for o in outcomes.values() if o.made and o.resolution_frame <= i)}"
        cv2.putText(c, f"t={i / fps:6.2f}s  frame {i}   shots resolved {done}  made {tally}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for j, (txt, col) in enumerate([("release (release model)", RELEASE),
                                        ("made", MADE), ("missed", MISSED),
                                        ("rim crop the model sees", RIM),
                                        ("hand-labelled release", TRUTH)]):
            cv2.putText(c, txt, (20 + j * 330, h - 200), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        writer.write(c)
    writer.release()
    print(f"wrote {args.render}")


if __name__ == "__main__":
    raise SystemExit(main())
