#!/usr/bin/env python3
"""Can a sliding made/missed window locate WHEN the ball went through the hoop?

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/test_rising_edge.py

The idea under test (a rising edge, not a peak): slide a window of the model's own trained
length forward past a detected shot. Windows that END before the ball reaches the rim
cannot contain the outcome; windows that end after it can. If the model responds to that,
P(made) steps up as the window's trailing edge crosses the make, and the step locates it --
without using ball detections at all.

A plateau cannot be localised, which is why the shot-release classifier needed kinematics.
An edge can be, so this is a genuinely different mechanism and worth measuring.

**The risk being measured.** This model is made-vs-*missed*, never made-vs-*nothing*. A
window ending before the outcome shows a shot in flight with no resolution -- input it
never saw in training -- and it is forced to emit one of two classes. It may read that as
"missed" (no ball through the net), which produces the wanted edge, or it may emit
anything at all.

Method: for each test clip with a confident rim arrival, build windows whose trailing edge
sits at a range of offsets from the arrival, and plot P(made) against that offset,
separately for true-made and true-missed clips. A usable edge means the made curve is low
before offset 0 and steps up after; the missed curve should stay low throughout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from bed.data_prep.rim_boxes import load_rim_track
from bed.data_prep.crop_clips import crop_around
from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD, uniform_sample_indices
from bed.training.train_video_clip import build_model

CLIPS = Path("datasets/shot_vs_noshot_clips")
BOXES = Path("shot_detection_cache_basket/boxes")
SPLIT = Path("data/processed/splits/shot_outcome_test.json")
ARRIVALS = Path("data/processed/rim_arrivals.json")
CKPT = Path("models/shot_outcome/slowfast_rim/v1/best_model.pt")

SRC_FPS = 60.0
WINDOW_SEC = 5.2      # the model's trained clip length
NUM_FRAMES = 32
RESIZE = 112
CROP_PX = 320
#: where the window's trailing edge sits relative to the rim arrival, in seconds
OFFSETS = [-0.5, -0.25, 0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=120, help="Test clips to use")
    ap.add_argument("--out", type=Path, default=Path("outputs/rising_edge.json"))
    return ap.parse_args()


def window_tensor(frames, end_frame, rim):
    """A model-shaped window whose trailing edge is `end_frame` (source-frame index)."""
    start = end_frame - int(WINDOW_SEC * SRC_FPS)
    idx = [int(round(v)) for v in np.linspace(start, end_frame - 1, NUM_FRAMES)]
    crops = []
    for i in idx:
        j = int(np.clip(i, 0, len(frames) - 1))
        crops.append(crop_around(frames[j], rim.at(j), CROP_PX, RESIZE))
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
    x = x[:, [2, 1, 0]]  # BGR -> RGB
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def main() -> int:
    from bed.common.config import resolve_device

    args = parse_args()
    device = torch.device(resolve_device(None))
    state = torch.load(CKPT, map_location=device, weights_only=False)
    model = build_model("slowfast", num_frames=NUM_FRAMES, num_classes=2)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()

    arrivals = {k.split("/")[1]: (k.split("/")[0], v)
                for k, v in json.loads(ARRIVALS.read_text()).items()}
    test_stems = json.loads(SPLIT.read_text())["test"]
    usable = [s for s in test_stems
              if s in arrivals and arrivals[s][1]["source"] == "rim_arrival"][:args.limit]
    print(f"{len(usable)} test clips with a confident rim arrival", flush=True)

    curves = {"made": [], "missed": []}
    with torch.no_grad():
        for n, stem in enumerate(usable, 1):
            class_dir, info = arrivals[stem]
            label = "made" if class_dir == "shot_made" else "missed"
            rim = load_rim_track(BOXES, class_dir, stem)
            if rim is None:
                continue
            cap = cv2.VideoCapture(str(CLIPS / class_dir / f"{stem}.mp4"))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
            if len(frames) < 10:
                continue

            row = []
            for off in OFFSETS:
                end = int(info["arrival_frame"] + off * SRC_FPS)
                x = window_tensor(frames, end, rim).unsqueeze(0).to(device)
                row.append(float(torch.softmax(model(x), dim=1)[0, 1]))
            curves[label].append(row)
            if n % 25 == 0:
                print(f"  {n}/{len(usable)}", flush=True)

    print(f"\n{'window end rel. arrival':<26}" + "".join(f"{o:>+8.1f}" for o in OFFSETS))
    summary = {}
    for label, rows in curves.items():
        if not rows:
            continue
        arr = np.array(rows)
        summary[label] = {"n": len(rows), "mean": arr.mean(0).tolist()}
        print(f"{'P(made) | true ' + label:<26}" + "".join(f"{v:>8.3f}" for v in arr.mean(0)))

    if "made" in summary and "missed" in summary:
        made = np.array(summary["made"]["mean"])
        missed = np.array(summary["missed"]["mean"])
        sep = made - missed
        print(f"{'separation (made-missed)':<26}" + "".join(f"{v:>8.3f}" for v in sep))
        before = [i for i, o in enumerate(OFFSETS) if o < 0]
        after = [i for i, o in enumerate(OFFSETS) if o > 0]
        step = float(sep[after].mean() - sep[before].mean())
        print(f"\nseparation before the arrival: {sep[before].mean():.3f}")
        print(f"separation after  the arrival: {sep[after].mean():.3f}")
        print(f"STEP at the arrival:           {step:+.3f}")
        print("\nA usable edge needs a large positive step AND near-zero separation before "
              "it.\nSeparation already high before the arrival means the model is reading "
              "the shot's\ntrajectory, not its outcome -- so the edge would not mark the make.")

    args.out.write_text(json.dumps({"offsets": OFFSETS, "curves": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
