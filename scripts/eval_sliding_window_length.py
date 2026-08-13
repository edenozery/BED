#!/usr/bin/env python3
"""Clip-level shot/no-shot accuracy by SLIDING a window across each labelled clip.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/eval_sliding_window_length.py

Protocol, per clip: slide a window of length W with a 1 s stride, score every window, and
predict "shot" if **any** window fires (max aggregation). That is how the pipeline
actually consumes continuous footage, and it fixes the flaw in
`eval_window_length.py`: a single fixed window silently cut the shot out of many clips
(the rim arrival sits at a median 3.43 s of a 5.13 s clip, so a central 2.5 s window
contained it in only 52% of them) and then scored the model wrong for correctly answering
"no shot". Sliding guarantees the event is inside some window.

Two asymmetries to keep in mind when reading the table, both reported:

* **Shorter windows give more windows per clip**, hence more chances to fire under max
  aggregation. That pushes short windows toward more positives, partly cancelling their
  bias toward "no shot". The comparison across W is therefore not perfectly clean.
* At W >= 5 s most clips (4.53-6.0 s) admit only **one** window, so that row is really
  "whole clip", not a sliding condition.

CAVEAT: this checkpoint was trained on these clips and no held-out split survives for it,
so absolute values are inflated by memorisation. Compare across rows, not against 1.0.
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
    ap.add_argument("--windows", type=str, default="1.5,2.5,3.5,4.53,5.0")
    ap.add_argument("--stride-sec", type=float, default=1.0)
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("outputs/sliding_window_eval.json"))
    return ap.parse_args()


def read_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def to_tensor(frames, indices, resize: int):
    clip = np.stack([cv2.resize(frames[i], (resize, resize)) for i in indices])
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
    fps = 30.0
    lengths = [float(v) for v in args.windows.split(",")]
    print(f"{len(items)} clips ({sum(l for _, l in items)} shot / "
          f"{sum(1 - l for _, l in items)} no_shot), stride {args.stride_sec}s, "
          f"max aggregation\n", flush=True)

    # decode once, reuse for every window length
    cache = {}
    for n, (path, label) in enumerate(items, 1):
        frames = read_frames(path)
        if len(frames) >= 4:
            cache[path] = frames
        if n % 100 == 0:
            print(f"  decoded {n}/{len(items)}", flush=True)
    print(f"  {len(cache)} clips decoded\n", flush=True)

    results = {}
    print(f"{'window':<9}{'win/clip':>9}{'acc':>8}{'AUC':>8}{'bal_acc':>9}"
          f"{'recall_shot':>12}{'recall_no':>11}")
    with torch.no_grad():
        for length in lengths:
            span = max(4, int(length * fps))
            stride = max(1, int(args.stride_sec * fps))
            scores, labels, counts = [], [], []
            for path, label in items:
                frames = cache.get(path)
                if frames is None:
                    continue
                starts = list(range(0, max(1, len(frames) - span + 1), stride))
                best = 0.0
                for start in starts:
                    sub = frames[start:start + span]
                    if len(sub) < 4:
                        continue
                    idx = np.linspace(0, len(sub) - 1, num_frames).round().astype(int)
                    x = to_tensor(sub, idx, resize).unsqueeze(0).to(device)
                    best = max(best, float(torch.softmax(model(x), dim=1)[0, 1]))
                scores.append(best)
                labels.append(label)
                counts.append(len(starts))

            scores, labels = np.array(scores), np.array(labels)
            report = evaluate(labels, scores, threshold=args.threshold)
            pred = (scores >= args.threshold).astype(int)
            rec_shot = float((pred[labels == 1] == 1).mean())
            rec_no = float((pred[labels == 0] == 0).mean())
            results[f"{length:.2f}s"] = dict(report.to_dict(), recall_shot=rec_shot,
                                             recall_no_shot=rec_no,
                                             windows_per_clip=float(np.mean(counts)))
            print(f"{length:>6.2f}s  {np.mean(counts):>8.1f}{report.accuracy:>8.3f}"
                  f"{report.roc_auc:>8.3f}{report.balanced_accuracy:>9.3f}"
                  f"{rec_shot:>12.3f}{rec_no:>11.3f}", flush=True)
            args.out.write_text(json.dumps(results, indent=1))

    print("\nmax aggregation means more windows = more chances to fire, so the "
          "windows/clip column\nis part of the story: a short window's positives are "
          "partly just extra attempts.")
    print("NOTE: trained on these clips; absolute values inflated. Compare across rows.")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
