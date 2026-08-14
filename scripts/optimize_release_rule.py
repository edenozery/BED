#!/usr/bin/env python3
"""Fit the release detection rule against the 50 hand-labelled clips.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/optimize_release_rule.py

Computes the release-model curve once per clip (cut-aware windowing), caches it, then
sweeps threshold / minimum-run-length / placement over the cached curves.

Scored on two strata separately, because mixing them would give a number that means
neither thing:

* **random** (25 clips) -- an unbiased estimate of real performance.
* **targeted** (25) -- clips chosen because the detector was uncertain on them. All five
  clips the labeller marked as having NO release fell here, which is what makes this half
  the useful test of false positives.

Tolerance is +/-5 source frames at 60 fps, the labeller's stated precision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

LABELS = Path("data/ground_truth/shot_release_frames.json")
CURVES = Path("outputs/label_curves.json")
TOL = 5


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-root", type=Path, default=Path("datasets/shot_vs_noshot_clips"))
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/release_model/s0/best_model.pt"))
    ap.add_argument("--window-sec", type=float, default=1.5)
    ap.add_argument("--stride-sec", type=float, default=0.05)
    ap.add_argument("--refresh", action="store_true")
    return ap.parse_args()


def compute_curves(args, labels):
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.scene_cuts import detect_scene_cuts, segments
    from bed.data_prep.crop_clips import crop_around
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.training.train_video_clip import build_model
    import cv2

    device = torch.device(resolve_device(None))
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck.get("config", {}) or {}
    num_frames, resize = cfg.get("num_frames", 32), cfg.get("resize", 112)
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()

    order = {o["clip"]: o for o in json.loads(Path("outputs/label_task/order.json").read_text())}
    out = {}
    for n, (stem, info) in enumerate(labels.items(), 1):
        cls = order[stem]["class"]
        cap = cv2.VideoCapture(str(args.clips_root / cls / f"{stem}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()

        track = {}
        tp = Path("data/processed/tracks/shot") / f"{stem}.jsonl"
        if tp.exists():
            for det in read_jsonl(tp):
                track[det.frame * 2] = det.center
        keys = sorted(track)
        cuts = detect_scene_cuts(args.clips_root / cls / f"{stem}.mp4")

        span = int(args.window_sec * fps)
        half, stride = span // 2, max(1, int(args.stride_sec * fps))
        plan = [(c, a) for a, b in segments(len(frames), cuts) for c in range(a + half, b - half, stride)]
        if not plan:
            out[stem] = {"fps": fps, "cuts": cuts, "samples": []}
            continue

        batch = []
        for c, _a in plan:
            idx = [int(np.clip(round(v), 0, len(frames) - 1))
                   for v in np.linspace(c - half, c + half - 1, num_frames)]
            last, crops = None, []
            for i in idx:
                if keys:
                    k = min(keys, key=lambda x: abs(x - i))
                    if abs(k - i) <= 3:
                        last = track[k]
                ctr = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
                crops.append(crop_around(frames[i], ctr, 560, resize))
            x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
            batch.append((x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD)
        probs = []
        with torch.no_grad():
            for i in range(0, len(batch), 16):
                o = model(torch.stack(batch[i:i + 16]).to(device))
                probs.extend(float(v) for v in torch.softmax(o, dim=1)[:, 1].cpu())
        out[stem] = {"fps": fps, "cuts": cuts,
                     "samples": [[int(c), int(a), round(p, 4)] for (c, a), p in zip(plan, probs)]}
        if n % 10 == 0:
            print(f"  curves {n}/{len(labels)}", flush=True)
    return out


#: Every placement estimator, all reading the same run of consecutive above-threshold
#: windows. `half` is half the window in frames -- the model starts responding when its
#: window END reaches the release, so every estimator anchored to the RISING side needs
#: that offset added, while ones anchored to the run's centre do not.
PLACEMENTS = ("middle", "halfmax", "centroid", "edge", "start", "peak")


def place(cs, ps, i, j, placement, thr, half, halfmax_frac=0.4):
    """Frame of the release for the run `ps[i:j]`, one estimator per name."""
    lo, hi = i, j - 1
    if placement == "middle":                       # midpoint of the run
        return cs[(lo + hi) // 2]
    if placement == "peak":                         # highest window
        return cs[max(range(lo, hi + 1), key=lambda k: ps[k])]
    if placement == "centroid":                     # probability-weighted centre of mass
        w = np.asarray(ps[lo:hi + 1], dtype=float)
        return float(np.average(np.asarray(cs[lo:hi + 1], dtype=float), weights=w))
    if placement == "halfmax":                      # rising crossing of half the run's own height
        level = thr + halfmax_frac * (max(ps[lo:hi + 1]) - thr)
        cross = next((k for k in range(lo, hi + 1) if ps[k] >= level), lo)
        return cs[cross] + half
    if placement == "start":                        # raw first above-threshold window
        return cs[lo]
    return cs[lo] + half                            # "edge": first window + half a window


def detect(curve, thr, minc, placement, half, min_sep_frames):
    by_seg = {}
    for c, a, p in curve["samples"]:
        by_seg.setdefault(a, []).append((c, p))
    cands = []
    for a, sel in by_seg.items():
        sel.sort()
        cs = [c for c, _ in sel]; ps = [p for _, p in sel]
        i = 0
        while i < len(ps):
            if ps[i] < thr:
                i += 1
                continue
            j = i
            while j < len(ps) and ps[j] >= thr:
                j += 1
            if j - i >= minc:
                cands.append((int(round(place(cs, ps, i, j, placement, thr, half))),
                              max(ps[i:j])))
            i = j
    cands.sort(key=lambda t: -t[1])
    kept = []
    for f, p in cands:
        if all(abs(f - k[0]) >= min_sep_frames for k in kept):
            kept.append((f, p))
    return sorted(kept)


def evaluate(curves, labels, thr, minc, placement, stratum=None, use_uncertain=False):
    hits = misses = fp = 0
    errs = []
    for stem, info in labels.items():
        if stratum and info["stratum"] != stratum:
            continue
        if info["kind"] == "uncertain" and not use_uncertain:
            continue
        curve = curves.get(stem)
        if not curve or not curve["samples"]:
            continue
        fps = curve["fps"]
        half = int(1.5 * fps) // 2
        dets = detect(curve, thr, minc, placement, half, int(2.0 * fps))
        if info["frame"] is None:                       # clip has no release
            fp += len(dets)
            continue
        near = [d for d in dets if abs(d[0] - info["frame"]) <= TOL]
        if near:
            hits += 1
            errs.append(min(abs(d[0] - info["frame"]) for d in near))
        else:
            misses += 1
        fp += len(dets) - len(near)
    total = hits + misses
    return {"recall": hits / total if total else float("nan"), "hits": hits, "n": total,
            "fp": fp, "mean_err": float(np.mean(errs)) if errs else float("nan")}


def main() -> int:
    args = parse_args()
    labels = json.loads(LABELS.read_text())
    if CURVES.exists() and not args.refresh:
        curves = json.loads(CURVES.read_text())
        print(f"using cached curves for {len(curves)} clips")
    else:
        print(f"computing curves for {len(labels)} clips (stride {args.stride_sec}s)", flush=True)
        curves = compute_curves(args, labels)
        CURVES.write_text(json.dumps(curves))
        print(f"wrote {CURVES}")

    print(f"\ntolerance +/-{TOL} frames @60fps\n")
    best = None
    print(f"{'place':<8}{'thr':>6}{'minc':>6} | {'RANDOM recall':>14}{'fp':>5}{'err':>7} | "
          f"{'TARGETED recall':>16}{'fp':>5}{'err':>7}")
    for placement in PLACEMENTS:
        for thr in (0.4, 0.5, 0.6, 0.7):
            for minc in (3, 5, 8, 12, 16, 20):
                r = evaluate(curves, labels, thr, minc, placement, "random")
                t = evaluate(curves, labels, thr, minc, placement, "targeted")
                score = (r["recall"] or 0) - 0.05 * r["fp"] - 0.02 * (t["fp"])
                if best is None or score > best[0]:
                    best = (score, placement, thr, minc, r, t)
                if minc in (5, 12, 20) and thr in (0.4, 0.5, 0.6, 0.7):
                    print(f"{placement:<8}{thr:>6.2f}{minc:>6} | "
                          f"{r['recall']:>13.2f}{r['fp']:>5}{r['mean_err']:>7.1f} | "
                          f"{t['recall']:>15.2f}{t['fp']:>5}{t['mean_err']:>7.1f}")
    _s, placement, thr, minc, r, t = best
    print(f"\nBEST: placement={placement} threshold={thr} min_consecutive={minc}")
    print(f"  random   recall {r['recall']:.2f} ({r['hits']}/{r['n']})  "
          f"extra detections {r['fp']}  mean err {r['mean_err']:.1f} frames")
    print(f"  targeted recall {t['recall']:.2f} ({t['hits']}/{t['n']})  "
          f"extra detections {t['fp']}  mean err {t['mean_err']:.1f} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
