#!/usr/bin/env python3
"""Stage 1 of the made/missed campaign: build rim-centered crops and artifacts to inspect.

    python3 scripts/build_rim_clips.py --all

Produces, for the clean 2002-clip pool (`shot_made` 736 + `shot_missed` 1266):

  data/processed/rim_arrivals.json      rim-arrival frame per clip, with a source tag
  data/processed/rim_clips_full/        rim-centered, whole clip
  data/processed/rim_clips_aligned/     rim-centered, +/-0.5 s on the rim arrival
  outputs/rim_inspection/               contact sheets + sample videos to review

The 1420-clip `*_rim_centric_small` set already in the repo is NOT reused: it is 112x112
(too small for ViT's 224) and it is exactly the ID-confounded subset -- its 684 missed
clips are a prefix cut of the ID axis, which is why prior made/missed numbers are not
usable. See CLAUDE.md.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

CLIPS_ROOT = Path("datasets/shot_vs_noshot_clips")
BOXES_ROOT = Path("shot_detection_cache_basket/boxes")
TRACKS_ROOT = Path("data/processed/tracks/shot")
PROCESSED = Path("data/processed")
CLASS_DIRS = (("shot_made", 1), ("shot_missed", 0))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arrivals", action="store_true", help="Compute rim arrivals")
    ap.add_argument("--render", action="store_true", help="Render both crop variants")
    ap.add_argument("--inspect", action="store_true", help="Build inspection artifacts")
    ap.add_argument("--all", action="store_true", help="All three stages")
    ap.add_argument("--crop-px", type=int, default=320)
    ap.add_argument("--out-px", type=int, default=224)
    ap.add_argument("--window-sec", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None, help="Clips per class (smoke test)")
    ap.add_argument("--samples", type=int, default=8, help="Clips to render into contact sheets")
    return ap.parse_args()


def stage_arrivals(args) -> dict:
    from bed.data_prep.rim_arrivals import build_arrivals, summarize

    print("[1/3] rim arrivals", flush=True)
    results = build_arrivals(
        CLIPS_ROOT, TRACKS_ROOT, BOXES_ROOT, PROCESSED / "rim_arrivals.json",
        class_dirs=CLASS_DIRS, limit=args.limit,
    )
    print(summarize(results))
    return results


def stage_render(args, arrivals: dict) -> None:
    from bed.data_prep.rim_clips import render_rim_clips

    for variant, window in (("full", None), ("aligned", args.window_sec)):
        out = PROCESSED / f"rim_clips_{variant}"
        print(f"[2/3] rendering rim_clips_{variant} -> {out}", flush=True)
        stats = render_rim_clips(
            CLIPS_ROOT, BOXES_ROOT, out, arrivals=arrivals, class_dirs=CLASS_DIRS,
            crop_px=args.crop_px, out_px=args.out_px, window_sec=window, limit=args.limit,
        )
        print(f"    {stats}", flush=True)


def _grab(path: Path, indices):
    """Read specific frame indices from a clip."""
    cap = cv2.VideoCapture(str(path))
    wanted, got, idx = set(indices), {}, 0
    while wanted:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            got[idx] = frame
            wanted.discard(idx)
        idx += 1
    cap.release()
    return got


def stage_inspect(args, arrivals: dict) -> None:
    """Contact sheets and sample videos -- the point is to catch a bad crop before
    spending ~14 h of SlowFast time training on it."""
    out_dir = Path("outputs/rim_inspection")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[3/3] inspection artifacts -> {out_dir}", flush=True)

    # prefer confidently-aligned clips, and show a couple of the flagged ones too
    confident = [k for k, v in arrivals.items() if v["source"] == "rim_arrival" and not v["rim_unstable"]]
    flagged = [k for k, v in arrivals.items() if v["rim_unstable"] or v["source"] == "clip_centre"]
    random.seed(0)
    picks = random.sample(confident, min(args.samples, len(confident)))
    picks += random.sample(flagged, min(2, len(flagged)))

    PANEL = 224
    for key in picks:
        info = arrivals[key]
        class_dir, stem = key.split("/")
        name = "made" if class_dir == "shot_made" else "missed"
        rows = []

        # Row 1: source frames around the arrival with the rim ringed and the crop box
        # drawn. Panels keep the 16:9 aspect -- squashing 1280x720 into a square moves
        # everything and once made a correctly-placed rim look wrong.
        offsets = [-30, -15, 0, 15, 30, 45]
        wide_w, wide_h = 398, PANEL
        src = CLIPS_ROOT / class_dir / f"{stem}.mp4"
        grabbed = _grab(src, [max(0, info["arrival_frame"] + o) for o in offsets])
        panels = []
        for off in offsets:
            frame = grabbed.get(max(0, info["arrival_frame"] + off))
            if frame is None:
                panels.append(np.zeros((wide_h, wide_w, 3), np.uint8))
                continue
            h, w = frame.shape[:2]
            rx, ry = info["rim_xy"]
            half = args.crop_px // 2
            cv2.circle(frame, (int(rx), int(ry)), 26, (0, 165, 255), 3)
            cv2.rectangle(frame, (int(rx - half), int(ry - half)),
                          (int(rx + half), int(ry + half)), (0, 255, 0), 3)
            p = cv2.resize(frame, (wide_w, wide_h))
            cv2.putText(p, f"{off:+d}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            panels.append(p)
        source_row = np.hstack(panels)
        # scale the whole row uniformly to the crop rows' width (aspect stays intact)
        target_w = PANEL * 6
        source_row = cv2.resize(source_row, (target_w, int(source_row.shape[0] * target_w / source_row.shape[1])))
        rows.append(source_row)

        # rows 2-3: the rendered crops, sampled evenly across each variant
        for variant in ("full", "aligned"):
            clip = PROCESSED / f"rim_clips_{variant}" / name / f"{stem}.mp4"
            panels = []
            if clip.exists():
                cap = cv2.VideoCapture(str(clip))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                idxs = [int(round(v)) for v in np.linspace(0, max(total - 1, 0), 6)]
                got = _grab(clip, idxs)
                for i in idxs:
                    p = got.get(i, np.zeros((PANEL, PANEL, 3), np.uint8))
                    p = cv2.resize(p, (PANEL, PANEL))
                    cv2.putText(p, f"{variant} {i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 165, 255), 2)
                    panels.append(p)
            while len(panels) < 6:
                panels.append(np.zeros((PANEL, PANEL, 3), np.uint8))
            rows.append(np.hstack(panels))

        sheet = np.vstack(rows)
        header = np.zeros((46, sheet.shape[1], 3), np.uint8)
        cv2.putText(header, f"{name}  {stem}  arrival@{info['arrival_frame']}  "
                            f"{info['source']}  rim_dist {info['rim_distance']}px  "
                            f"ball_cov {info['ball_coverage']}"
                            + ("  [RIM UNSTABLE]" if info["rim_unstable"] else ""),
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"{name}_{stem}.png"), np.vstack([header, sheet]))

    # a handful of playable crop clips, so motion can be judged rather than stills
    for variant in ("full", "aligned"):
        for key in picks[:4]:
            class_dir, stem = key.split("/")
            name = "made" if class_dir == "shot_made" else "missed"
            src = PROCESSED / f"rim_clips_{variant}" / name / f"{stem}.mp4"
            if src.exists():
                (out_dir / f"sample_{variant}_{name}_{stem}.mp4").write_bytes(src.read_bytes())

    flagged_rows = [f"{k},{v['source']},unstable={v['rim_unstable']},cov={v['ball_coverage']}"
                    for k, v in sorted(arrivals.items())
                    if v["rim_unstable"] or v["source"] != "rim_arrival"]
    (out_dir / "flagged_clips.csv").write_text("\n".join(flagged_rows) + "\n")
    print(f"    {len(list(out_dir.glob('*.png')))} contact sheets, "
          f"{len(list(out_dir.glob('*.mp4')))} sample clips, "
          f"{len(flagged_rows)} flagged clips listed", flush=True)


def main() -> int:
    args = parse_args()
    if args.all:
        args.arrivals = args.render = args.inspect = True

    arrivals_path = PROCESSED / "rim_arrivals.json"
    arrivals = stage_arrivals(args) if args.arrivals else (
        json.loads(arrivals_path.read_text()) if arrivals_path.exists() else {})

    if args.render:
        stage_render(args, arrivals)
    if args.inspect:
        stage_inspect(args, arrivals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
