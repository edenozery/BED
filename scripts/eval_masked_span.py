#!/usr/bin/env python3
"""Can "show only N seconds, black out the rest" detect shots on the labelled clips?

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/eval_masked_span.py

The probe: feed the model its normal 5 s / 32-frame window, but make only a contiguous
span of it real video and mask everything else. Slide that span through the window and
record P(shot) at each position. If the model's decision rests on a short moment -- the
ball reaching the rim -- then some position should score high while the rest score low,
and the *maximum* over positions should still classify the clip correctly.

Before reading any timing off this, it has to survive the basic test: does it still
*detect*? That is what this measures, against the unmasked window as the baseline.

Swept to find the best configuration, all from one inference pass since every aggregation
is computed from the same stored per-position probabilities:

* **visible span** 1.0-3.0 s
* **fill** black / grey (per-clip mean) / freeze (edge frame held)
* **aggregation** max / mean / top-2 mean

Each fill is off-distribution in a different way -- the model never saw black frames, grey
is closer to natural statistics, freeze keeps plausible appearance but removes motion.
Every position within a run carries the same amount of fill, so positions stay comparable
to each other regardless.

CAVEAT: this checkpoint was trained on these clips and no held-out split survives for it,
so absolute numbers are inflated. Compare configurations against each other and against
the unmasked baseline measured the same way.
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
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--spans", type=str, default="1.0,1.5,2.0,2.5,3.0",
                    help="Visible span lengths in seconds")
    ap.add_argument("--fills", type=str, default="black,grey,freeze")
    ap.add_argument("--stride-sec", type=float, default=0.5)
    ap.add_argument("--window-sec", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=Path("outputs/masked_span_eval.json"))
    return ap.parse_args()


def load_clip(path: Path, num_frames: int, resize: int):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) < 4:
        return None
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
    from bed.shot_classification.attribution import masked_span_probs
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

    spans = [float(v) for v in args.spans.split(",")]
    fills = args.fills.split(",")
    # frames per second of the 32-sample window
    samples_per_sec = num_frames / args.window_sec
    stride_frames = max(1, int(round(args.stride_sec * samples_per_sec)))

    print(f"{len(items)} clips ({sum(l for _, l in items)} shot / "
          f"{sum(1 - l for _, l in items)} no_shot)")
    print(f"window {args.window_sec}s / {num_frames} samples -> "
          f"{samples_per_sec:.1f} samples per second, stride {stride_frames} samples "
          f"({args.stride_sec}s)\n", flush=True)

    # per-position probabilities, stored so every aggregation is free afterwards
    store = {f"{fill}|{span}": [] for fill in fills for span in spans}
    labels, baseline = [], []
    for n, (path, label) in enumerate(items, 1):
        clip = load_clip(path, num_frames, resize)
        if clip is None:
            continue
        labels.append(label)
        with torch.no_grad():
            baseline.append(float(torch.softmax(
                model(clip.unsqueeze(0).to(device)), dim=1)[0, 1]))
        for fill in fills:
            for span in spans:
                visible = max(1, int(round(span * samples_per_sec)))
                store[f"{fill}|{span}"].append(
                    masked_span_probs(model, clip, device, visible, stride_frames, fill))
        if n % 25 == 0:
            print(f"  {n}/{len(items)}", flush=True)

    labels = np.array(labels)
    base_report = evaluate(labels, np.array(baseline))
    print(f"\nBASELINE unmasked full window: acc {base_report.accuracy:.3f}  "
          f"AUC {base_report.roc_auc:.3f}  bal_acc {base_report.balanced_accuracy:.3f}\n")

    aggregations = {
        "max": lambda p: float(np.max(p)),
        "mean": lambda p: float(np.mean(p)),
        "top2": lambda p: float(np.mean(sorted(p)[-2:])),
    }
    results = {"baseline": base_report.to_dict()}
    print(f"{'fill':<8}{'span':>6}{'pos':>5}{'agg':>7}{'acc':>8}{'AUC':>8}"
          f"{'bal_acc':>9}{'rec_shot':>10}{'rec_no':>9}")
    rows = []
    for fill in fills:
        for span in spans:
            per_clip = store[f"{fill}|{span}"]
            npos = len(per_clip[0]) if per_clip else 0
            for name, fn in aggregations.items():
                scores = np.array([fn(p) for p in per_clip])
                report = evaluate(labels, scores)
                pred = (scores >= 0.5).astype(int)
                rec_shot = float((pred[labels == 1] == 1).mean())
                rec_no = float((pred[labels == 0] == 0).mean())
                key = f"{fill}|{span}|{name}"
                results[key] = dict(report.to_dict(), recall_shot=rec_shot,
                                    recall_no_shot=rec_no, positions=npos)
                rows.append((report.roc_auc, key))
                print(f"{fill:<8}{span:>6.1f}{npos:>5}{name:>7}{report.accuracy:>8.3f}"
                      f"{report.roc_auc:>8.3f}{report.balanced_accuracy:>9.3f}"
                      f"{rec_shot:>10.3f}{rec_no:>9.3f}", flush=True)

    rows.sort(reverse=True)
    print(f"\nbest by AUC: {rows[0][1]} at {rows[0][0]:.3f} "
          f"(baseline {base_report.roc_auc:.3f})")
    print("NOTE: trained on these clips; absolute values inflated. Compare rows.")
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
