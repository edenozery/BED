#!/usr/bin/env python3
"""Shot/no-shot accuracy as a function of inference window length.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/eval_window_length.py

On continuous footage the classifier's positive rate scales with window length -- 0.25 at
3 s, 0.66 at 5 s, 0.74 at 6 s -- and the median probability moves from 0.02 to 0.99. That
is suspicious given what the training set looks like:

    no_shot clips: 4.53 s, 99.9% of them (2 distinct durations in 1438 clips)
    shot clips:    4.53-6.00 s, median 5.13 s, 46 distinct durations

Duration alone nearly separates the classes there, and it reaches the model as apparent
motion speed, since 32 frames are sampled from however long the clip is. So the model may
have learned "slower apparent motion => shot", in which case window length at inference
acts as a bias knob rather than a neutral parameter.

Firing less often is not the same as being right more often. This measures **accuracy and
AUC on the labelled clips** at each window length, to separate "shorter windows are better"
from "shorter windows just say no more".

CAVEAT, and it is a large one: this checkpoint was trained on these clips and no held-out
split for it was preserved, so the absolute numbers are inflated by memorisation. What is
comparable is the *shape* across window lengths -- every length is scored on identical
clips with identical contamination, so the relative ranking is meaningful even though the
level is not.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, default=Path("data/processed/crop_clips"))
    ap.add_argument("--windows", type=str, default="1.5,2.5,3.0,3.5,4.0,4.53,5.0")
    ap.add_argument("--per-class", type=int, default=350)
    ap.add_argument("--position", type=str, default="centre", choices=["centre", "tail"])
    ap.add_argument("--out", type=Path, default=Path("outputs/window_length_eval.json"))
    return ap.parse_args()


def load_span(path: Path, window_sec, num_frames: int, resize: int, position: str):
    """Sample `num_frames` from a sub-span of the clip, or the whole clip if window_sec is None."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    fps = 30.0
    if len(frames) < 4:
        return None

    if window_sec is not None:
        span = min(len(frames), max(4, int(window_sec * fps)))
        start = (len(frames) - span) // 2 if position == "centre" else len(frames) - span
        frames = frames[start:start + span]

    idx = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
    clip = np.stack([cv2.resize(frames[i], (resize, resize)) for i in idx])
    x = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255.0
    x = x[:, [2, 1, 0]]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (x - mean) / std


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.registry import ModelRegistry
    from bed.evaluation.classification import evaluate
    from bed.training.train_video_clip import build_model

    args = parse_args()
    device = torch.device(resolve_device(None))
    entry = ModelRegistry().get("shot_classification", "slowfast")
    checkpoint = torch.load(entry.path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {}) or {}
    num_frames, resize = config.get("num_frames", 32), config.get("resize", 112)
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device).eval()

    random.seed(0)
    items = []
    for class_dir, label in (("no_shot", 0), ("shot", 1)):
        files = sorted((args.clips / class_dir).glob("*.mp4"))
        items += [(f, label) for f in random.sample(files, min(args.per_class, len(files)))]
    print(f"{len(items)} clips ({sum(l for _, l in items)} shot / "
          f"{sum(1 - l for _, l in items)} no_shot), position={args.position}\n", flush=True)

    lengths = [float(v) for v in args.windows.split(",")] + [None]
    results = {}
    print(f"{'window':<9}{'acc':>8}{'AUC':>8}{'bal_acc':>9}{'pos rate':>10}{'recall_shot':>12}{'recall_no':>11}")
    with torch.no_grad():
        for length in lengths:
            probs, labels = [], []
            for path, label in items:
                x = load_span(path, length, num_frames, resize, args.position)
                if x is None:
                    continue
                probs.append(float(torch.softmax(model(x.unsqueeze(0).to(device)), dim=1)[0, 1]))
                labels.append(label)
            probs, labels = np.array(probs), np.array(labels)
            report = evaluate(labels, probs)
            pred = (probs >= 0.5).astype(int)
            rec_shot = float((pred[labels == 1] == 1).mean())
            rec_no = float((pred[labels == 0] == 0).mean())
            key = "full clip" if length is None else f"{length:.2f}s"
            results[key] = dict(report.to_dict(), recall_shot=rec_shot, recall_no_shot=rec_no,
                                positive_rate=float(pred.mean()))
            print(f"{key:<9}{report.accuracy:>8.3f}{report.roc_auc:>8.3f}"
                  f"{report.balanced_accuracy:>9.3f}{pred.mean():>10.3f}"
                  f"{rec_shot:>12.3f}{rec_no:>11.3f}", flush=True)

    print("\nAUC is threshold-free, so it separates 'the model discriminates better' from "
          "'the model\njust says no more often'. A flat AUC with a falling positive rate "
          "means window length is\nonly moving the operating point, not improving the model.")
    print("NOTE: trained on these clips; absolute values are inflated. Compare across rows.")
    args.out.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
