#!/usr/bin/env python3
"""Contact sheets for hand-labelling shot releases.

    python3 scripts/make_label_sheets.py

One sheet per clip: the WHOLE clip at every Nth frame, ball-centred, each panel stamped
with its source frame number. Read the release frame straight off the image.

Two deliberate choices:

* **The whole clip, not a window around a prediction.** Centring the sheet on what the
  detector thinks would anchor the labels to it, and the measured error would come out
  smaller than it really is. Nothing on the sheet indicates where any method believes the
  release to be.
* **Every 4th frame at 60 fps** is 0.067 s per panel, finer than the labeller's stated
  +/-5 frame tolerance, so the sampling costs no precision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", type=Path, default=Path("outputs/label_selection.json"))
    ap.add_argument("--clips-root", type=Path, default=Path("datasets/shot_vs_noshot_clips"))
    ap.add_argument("--out", type=Path, default=Path("outputs/label_task"))
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--panel", type=int, default=300)
    ap.add_argument("--per-row", type=int, default=10)
    ap.add_argument("--crop", type=int, default=460)
    return ap.parse_args()


def main() -> int:
    from bed.common.detections import read_jsonl

    def clamped_crop(frame, centre, size, out):
        """Crop that slides to stay inside the frame instead of padding with black.

        `crop_clips.crop_around` pads, which is right for a model (it keeps the ball at a
        fixed offset) but wrong for a human reading a sheet -- half the panel goes black
        whenever the ball nears an edge.
        """
        h, w = frame.shape[:2]
        half = size // 2
        x = int(np.clip(centre[0] - half, 0, max(0, w - size)))
        y = int(np.clip(centre[1] - half, 0, max(0, h - size)))
        return cv2.resize(frame[y:y + size, x:x + size], (out, out))

    args = parse_args()
    sel = json.loads(args.selection.read_text())["selected"]
    args.out.mkdir(parents=True, exist_ok=True)
    P = args.panel

    order = []
    for n, row in enumerate(sel, 1):
        stem, cls = row["clip"], row["class"]
        cap = cv2.VideoCapture(str(args.clips_root / cls / f"{stem}.mp4"))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if len(frames) < 20:
            continue

        track = {}
        tp = Path("data/processed/tracks/shot") / f"{stem}.jsonl"
        if tp.exists():
            for det in read_jsonl(tp):
                track[det.frame * 2] = det.center
        keys = sorted(track)

        panels, last = [], None
        for i in range(0, len(frames), args.every):
            if keys:
                k = min(keys, key=lambda x: abs(x - i))
                if abs(k - i) <= 3:
                    last = track[k]
            ctr = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
            p = clamped_crop(frames[i], ctr, args.crop, P)
            cv2.rectangle(p, (0, 0), (P - 1, P - 1), (70, 70, 70), 1)
            cv2.rectangle(p, (0, 0), (78, 26), (0, 0, 0), -1)
            cv2.putText(p, str(i), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 235, 255), 2)
            panels.append(p)

        rows = []
        for r in range(0, len(panels), args.per_row):
            chunk = panels[r:r + args.per_row]
            while len(chunk) < args.per_row:
                chunk.append(np.zeros((P, P, 3), np.uint8))
            rows.append(np.hstack(chunk))
        sheet = np.vstack(rows)
        hdr = np.zeros((46, sheet.shape[1], 3), np.uint8)
        cv2.putText(hdr, f"CLIP {n:02d}/{len(sel)}   {stem}   {len(frames)} frames @ 60fps"
                         f"   panels every {args.every} frames   -> give the RELEASE frame number",
                    (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        out = args.out / f"{n:02d}_{stem}.png"
        cv2.imwrite(str(out), np.vstack([hdr, sheet]))
        order.append({"n": n, "clip": stem, "class": cls, "sheet": str(out),
                      "frames": len(frames), "stratum": row["stratum"], "why": row["why"]})

    (args.out / "order.json").write_text(json.dumps(order, indent=1))
    (args.out / "labels_template.csv").write_text(
        "clip,release_frame\n" + "".join(f"{o['clip']},\n" for o in order))
    print(f"wrote {len(order)} sheets to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
