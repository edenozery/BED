#!/usr/bin/env python3
"""Render halfmax and middle-of-run release placement side by side on one video.

    python3 scripts/render_placement_compare.py

Both placements read the *same* P(shot) curve and the same runs -- detection is identical,
only where inside a run the release is stamped differs. So this renders one curve with two
sets of markers, and flashes the frame in each method's colour when its marker fires.

On the 50 hand-labelled clips halfmax wins clearly (80% vs 56% within +/-5 frames), but on
this particular video middle scores slightly better (2.4 vs 3.3 frames mean). That is
expected: middle was chosen *on* these 7 releases, so its number here is fitted. This
render exists to inspect the disagreement frame by frame rather than trust either number.

Inputs are the JSON written by `release_detect.py --placement {halfmax,middle}`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TRUE_RELEASES = [70, 458, 806, 1123, 1454, 1691, 1868]

HALFMAX = (255, 120, 255)   # magenta
MIDDLE = (80, 180, 255)     # orange
TRUTH = (0, 255, 255)       # cyan
CUT = (140, 140, 140)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--halfmax", type=Path, default=Path("outputs/release_halfmax.json"))
    ap.add_argument("--middle", type=Path, default=Path("outputs/release_middle.json"))
    ap.add_argument("--out", type=Path, default=Path("outputs/release_placement_compare.mp4"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--hold", type=float, default=1.0,
                    help="Seconds to hold each marker's flash on screen")
    return ap.parse_args()


def nearest_truth(frame: int, tol: int = 30):
    near = [t for t in TRUE_RELEASES if abs(t - frame) <= tol]
    return min(near, key=lambda t: abs(t - frame)) if near else None


def main() -> int:
    args = parse_args()
    hm = json.loads(args.halfmax.read_text())
    mid = json.loads(args.middle.read_text())
    fps = hm.get("fps", 30.0)
    cuts = hm.get("cuts", [])

    # both runs share the curve; take it from halfmax
    samples = sorted((int(c["frame"]), float(c["prob"])) for c in hm["curve"])
    gaps = [b - a for (a, _), (b, _) in zip(samples, samples[1:])]
    max_join = max(4, 2 * int(np.median(gaps))) if gaps else 4

    hm_frames = [d["frame"] for d in hm["detections"]]
    mid_frames = [d["frame"] for d in mid["detections"]]

    print(f"halfmax: {hm_frames}")
    print(f"middle : {mid_frames}")
    print(f"\n{'truth':>7}{'halfmax':>10}{'err':>7}{'middle':>10}{'err':>7}{'winner':>10}")
    hm_err, mid_err = [], []
    for t in TRUE_RELEASES:
        h = min((f for f in hm_frames if abs(f - t) <= 30), key=lambda f: abs(f - t), default=None)
        m = min((f for f in mid_frames if abs(f - t) <= 30), key=lambda f: abs(f - t), default=None)
        eh = abs(h - t) if h is not None else None
        em = abs(m - t) if m is not None else None
        if eh is not None:
            hm_err.append(eh)
        if em is not None:
            mid_err.append(em)
        win = "-" if eh is None or em is None or eh == em else ("halfmax" if eh < em else "middle")
        print(f"{t:>7}{(h if h is not None else 'MISS'):>10}{(eh if eh is not None else '-'):>7}"
              f"{(m if m is not None else 'MISS'):>10}{(em if em is not None else '-'):>7}{win:>10}")
    print(f"\nhalfmax mean |err| {np.mean(hm_err):.1f} frames over {len(hm_err)}/7"
          f"   middle mean |err| {np.mean(mid_err):.1f} frames over {len(mid_err)}/7")

    cap = cv2.VideoCapture(str(args.video))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    total = len(frames)
    h_, w = frames[0].shape[:2]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h_))
    sy, sh = h_ - 190, 165
    hold = int(args.hold * fps)
    curve = {f: p for f, p in samples}

    for i, frame in enumerate(frames):
        c = frame.copy()

        # frame flash: a coloured border per method, insets so both can show at once
        for dets, colour, name, inset in ((hm_frames, HALFMAX, "HALFMAX", 0),
                                          (mid_frames, MIDDLE, "MIDDLE", 14)):
            for f in dets:
                if 0 <= i - f < hold:
                    cv2.rectangle(c, (inset, inset), (w - 1 - inset, h_ - 1 - inset), colour, 6)
                    t = nearest_truth(f)
                    lab = f"{name}  frame {f}" + (f"  ({f - t:+d} frames)" if t is not None else "  (no truth)")
                    y = 150 if inset == 0 else 205
                    (tw, th), b = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
                    cv2.rectangle(c, (52, y - th - 10), (60 + tw + 8, y + b + 10), (0, 0, 0), -1)
                    cv2.putText(c, lab, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 3)
        for t in TRUE_RELEASES:
            if 0 <= i - t < hold:
                cv2.putText(c, f"TRUTH  frame {t}", (60, 265),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, TRUTH, 3)

        # ---- curve strip -------------------------------------------------------------
        cv2.rectangle(c, (0, sy - 4), (w, h_), (0, 0, 0), -1)
        for frac, lab in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
            y = int(sy + sh * (1 - frac))
            cv2.line(c, (34, y), (w, y), (55, 55, 55), 1)
            cv2.putText(c, lab, (6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        for cf in cuts:
            x = int(cf * w / total)
            cv2.line(c, (x, sy), (x, h_), CUT, 1)
        ty = int(sy + sh * (1 - args.threshold))
        cv2.line(c, (34, ty), (w, ty), (0, 170, 255), 1)

        for (f0, p0), (f1, p1) in zip(samples, samples[1:]):
            if f1 - f0 > max_join:
                continue
            above = p0 >= args.threshold and p1 >= args.threshold
            cv2.line(c, (int(f0 * w / total), int(sy + sh * (1 - p0))),
                     (int(f1 * w / total), int(sy + sh * (1 - p1))),
                     (120, 255, 120) if above else (235, 235, 235), 3 if above else 2)

        # truth first, then the two methods, so a disagreement is visible as three ticks
        for t in TRUE_RELEASES:
            cv2.line(c, (int(t * w / total), sy), (int(t * w / total), h_), TRUTH, 2)
        for f in hm_frames:
            x = int(f * w / total)
            cv2.line(c, (x, sy), (x, sy + sh // 2), HALFMAX, 2)
            cv2.drawMarker(c, (x, sy + 8), HALFMAX, cv2.MARKER_TRIANGLE_DOWN, 12, 2)
        for f in mid_frames:
            x = int(f * w / total)
            cv2.line(c, (x, sy + sh // 2), (x, h_), MIDDLE, 2)
            cv2.drawMarker(c, (x, h_ - 8), MIDDLE, cv2.MARKER_TRIANGLE_UP, 12, 2)
        cv2.line(c, (int(i * w / total), sy), (int(i * w / total), h_), (255, 255, 255), 1)

        cv2.rectangle(c, (0, 0), (w, 60), (0, 0, 0), -1)
        p = curve.get(min(curve, key=lambda k: abs(k - i))) if curve else float("nan")
        cv2.putText(c, f"t={i / fps:6.2f}s  frame {i}  P(shot)={p:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for j, (txt, col) in enumerate([("halfmax (top ticks)", HALFMAX),
                                        ("middle of run (bottom ticks)", MIDDLE),
                                        ("ground truth", TRUTH),
                                        ("scene cut", CUT),
                                        ("P(shot) above threshold", (120, 255, 120))]):
            cv2.putText(c, txt, (20 + j * 380, h_ - 200), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        writer.write(c)
    writer.release()
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
