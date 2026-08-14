#!/usr/bin/env python3
"""Choose clips to hand-label, stratified by how the detector behaves on them.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/select_label_clips.py --pool 150 --pick 50

Labelling 50 clips is a fixed budget, so which 50 matters more than the number. Picking
only hard cases tunes the thresholds but leaves no honest estimate of real accuracy;
picking at random gives the estimate but teaches little about the failure modes. So the
selection is half and half, and the two halves are scored separately:

* **random**   -- an unbiased sample, for measuring how the method actually performs.
* **targeted** -- clips sitting near a decision boundary: no qualifying run, several
  qualifying runs, a run only just long enough, or a peak only just over threshold.
  These are where the thresholds are decided.

Runs the full detector on each candidate first (cut detection, cut-aware windows, the
release model) and records the run statistics that the thresholds depend on.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-root", type=Path, default=Path("datasets/shot_vs_noshot_clips"))
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/release_model/s0/best_model.pt"))
    ap.add_argument("--pool", type=int, default=150, help="Candidates to analyse")
    ap.add_argument("--pick", type=int, default=50)
    ap.add_argument("--window-sec", type=float, default=1.5)
    ap.add_argument("--stride-sec", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-consecutive", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs/label_selection.json"))
    return ap.parse_args()


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.scene_cuts import detect_scene_cuts, segments
    from bed.data_prep.crop_clips import crop_around
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.training.train_video_clip import build_model

    args = parse_args()
    device = torch.device(resolve_device(None))
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck.get("config", {}) or {}
    num_frames, resize = cfg.get("num_frames", 32), cfg.get("resize", 112)
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()

    candidates = []
    for cls in ("shot_made", "shot_missed"):
        candidates += [(cls, p) for p in sorted((args.clips_root / cls).glob("*.mp4"))]
    random.seed(args.seed)
    random.shuffle(candidates)
    candidates = candidates[:args.pool]
    print(f"analysing {len(candidates)} candidate clips", flush=True)

    import cv2
    rows = []
    for n, (cls, path) in enumerate(candidates, 1):
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if len(frames) < 120:
            continue

        track_path = Path("data/processed/tracks/shot") / f"{path.stem}.jsonl"
        track = {}
        if track_path.exists():
            for det in read_jsonl(track_path):
                track[det.frame * 2] = det.center     # tracks are at stride 2
        keys = sorted(track)

        cuts = detect_scene_cuts(path)
        span = int(args.window_sec * fps)
        half, stride = span // 2, max(1, int(args.stride_sec * fps))
        plan = []
        for a, b in segments(len(frames), cuts):
            plan += [(c, a) for c in range(a + half, b - half, stride)]
        if not plan:
            continue

        batch, probs = [], []
        for c, _a in plan:
            idx = [int(np.clip(round(v), 0, len(frames) - 1))
                   for v in np.linspace(c - half, c + half - 1, num_frames)]
            last, crops = None, []
            for i in idx:
                if keys:
                    k = min(keys, key=lambda x: abs(x - i))
                    if abs(k - i) <= 2:
                        last = track[k]
                ctr = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
                crops.append(crop_around(frames[i], ctr, 560, resize))
            x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
            batch.append((x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD)
        with torch.no_grad():
            for i in range(0, len(batch), 16):
                out = model(torch.stack(batch[i:i + 16]).to(device))
                probs.extend(float(v) for v in torch.softmax(out, dim=1)[:, 1].cpu())

        # run statistics, per segment
        by_seg = {}
        for (c, a), p in zip(plan, probs):
            by_seg.setdefault(a, []).append((c, p))
        runs = []
        for a, sel in by_seg.items():
            sel.sort()
            cs = [c for c, _ in sel]; ps = [p for _, p in sel]
            i = 0
            while i < len(ps):
                if ps[i] < args.threshold:
                    i += 1
                    continue
                j = i
                while j < len(ps) and ps[j] >= args.threshold:
                    j += 1
                runs.append({"len": j - i, "max": max(ps[i:j]),
                             "mid": int(cs[(i + j - 1) // 2])})
                i = j
        qualifying = [r for r in runs if r["len"] >= args.min_consecutive]
        rows.append({"clip": path.stem, "class": cls, "frames": len(frames), "fps": fps,
                     "cuts": cuts, "n_runs": len(runs), "n_qualifying": len(qualifying),
                     "max_prob": max(probs), "runs": runs,
                     "predicted": qualifying[0]["mid"] if qualifying else None,
                     "longest_run": max([r["len"] for r in runs], default=0)})
        if n % 20 == 0:
            print(f"  {n}/{len(candidates)}", flush=True)

    # --- stratify ---------------------------------------------------------------------
    def is_targeted(r):
        if r["n_qualifying"] == 0:
            return "no qualifying run"
        if r["n_qualifying"] > 1:
            return "multiple qualifying runs"
        if r["longest_run"] <= args.min_consecutive + 1:
            return "run only just long enough"
        if r["max_prob"] < 0.65:
            return "peak only just over threshold"
        if r["cuts"]:
            return "cut inside the clip"
        return None

    for r in rows:
        r["why"] = is_targeted(r)
    targeted = [r for r in rows if r["why"]]
    easy = [r for r in rows if not r["why"]]
    random.shuffle(targeted); random.shuffle(easy)

    half_pick = args.pick // 2
    chosen = easy[:half_pick] + targeted[:args.pick - half_pick]
    for r in chosen:
        r["stratum"] = "targeted" if r["why"] else "random"

    print(f"\n{len(rows)} analysed: {len(easy)} unremarkable, {len(targeted)} near a boundary")
    from collections import Counter
    for why, k in Counter(r["why"] for r in targeted).most_common():
        print(f"   {k:4d}  {why}")
    print(f"\nselected {len(chosen)}: "
          f"{sum(1 for r in chosen if r['stratum'] == 'random')} random / "
          f"{sum(1 for r in chosen if r['stratum'] == 'targeted')} targeted")
    args.out.write_text(json.dumps({"selected": chosen, "analysed": len(rows)}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
