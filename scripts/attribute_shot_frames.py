#!/usr/bin/env python3
"""Time each detected shot from frame attribution instead of a sliding window.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/attribute_shot_frames.py

For every shot in the pipeline's output, build one window around it, score it, and ask
which frames the score depended on -- by temporal occlusion (reference) and Grad-CAM
(cheap). The peak of that curve is a timing estimate.

Why bother when the rising edge already exists: the edge needs windows *without* the shot
to score differently from windows *with* it, and on 3 of 7 shots a neighbouring shot sits
inside every window in the search range, pinning the curve at 0.99. Attribution works
inside a single saturated window, so it should still produce an answer there.

Validated against two independent references already computed by the pipeline:
the **kinematic release** (ball trajectory) and the **geometric rim arrival** (ball track
vs rim detection). Neither is labelled ground truth, so agreement is corroboration rather
than accuracy -- but they share no inputs with the classifier, so agreement is meaningful.

`concentration` guards the read: 1.0 means one frame carries the whole decision, 0.0 means
the model used the window uniformly and no timing can be read off it at all.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

CACHE = Path("outputs/cache/finals2025_0-2013_c0.1")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--events", type=Path, default=Path("outputs/pipeline_final.json"))
    ap.add_argument("--window-sec", type=float, default=5.0,
                    help="Window to attribute over. 5.0s is the detection optimum; "
                         "attribution does not need the short timing window because it "
                         "does not rely on an off-state.")
    ap.add_argument("--occlusion-span", type=int, default=1,
                    help="Frames neutralised per occlusion step")
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--out", type=Path, default=Path("outputs/shot_attribution.json"))
    return ap.parse_args()


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.registry import ModelRegistry
    from bed.common.video_io import VideoReader
    from bed.data_prep.embeddings import crop_ball_context
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.shot_classification.attribution import (
        gradcam_attribution, occlusion_attribution, sanity_check)
    from bed.training.train_video_clip import build_model

    args = parse_args()
    events = json.loads(args.events.read_text())
    fps, shots = events["fps"], events["shots"]

    frames = []
    with VideoReader(args.video) as reader:
        for i, frame in enumerate(reader.frames()):
            if i >= args.end:
                break
            frames.append(frame)
    track = [None] * len(frames)
    for det in read_jsonl(CACHE / "ball_track.jsonl"):
        if 0 <= det.frame < len(frames):
            track[det.frame] = det

    rim = {int(k): v for k, v in json.loads((CACHE / "rim_s5.json").read_text()).items()}
    rim_frames = sorted(rim)

    device = torch.device(resolve_device(None))
    entry = ModelRegistry().get("shot_classification", "slowfast")
    checkpoint = torch.load(entry.path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {}) or {}
    num_frames, resize = config.get("num_frames", 32), config.get("resize", 112)

    def fresh_model():
        return build_model("slowfast", num_frames=num_frames, num_classes=2)

    model = fresh_model()
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device).eval()

    def build_clip(end_frame: int):
        """The window the model scores, plus the source-frame index of each sample."""
        span = int(args.window_sec * fps)
        idx = [int(np.clip(round(v), 0, len(frames) - 1))
               for v in np.linspace(end_frame - span, end_frame - 1, num_frames)]
        last = None
        crops = []
        for i in idx:
            det = track[i]
            if det is not None:
                last = det
            crops.append(crop_ball_context(frames[i], last, out_size=resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        x = x[:, [2, 1, 0]]
        return (x - IMAGENET_MEAN) / IMAGENET_STD, idx

    def geometric_arrival(release: int):
        best = (None, 1e9)
        for f in range(release, min(release + int(4 * fps), len(frames))):
            det = track[f]
            if det is None:
                continue
            nearest = min(rim_frames, key=lambda x: abs(x - f))
            if abs(nearest - f) > 30:
                continue
            dist = float(np.hypot(det.center[0] - rim[nearest][0], det.center[1] - rim[nearest][1]))
            if dist < best[1]:
                best = (f, dist)
        return best[0]

    results = []
    print(f"attributing over a {args.window_sec:.1f}s window, {num_frames} samples "
          f"({args.window_sec / num_frames * 1000:.0f} ms apart)\n", flush=True)
    header = (f"{'#':>2} {'release':>9} {'arrival':>9} | {'occl peak':>10}{'conc':>7} "
              f"| {'cam peak':>9}{'conc':>7} | {'occl-arr':>9}{'occl-rel':>9}")
    print(header, flush=True)

    for n, shot in enumerate(shots, 1):
        release = shot["release_frame"]
        arrival = shot["window_end_frame"]
        # centre the window a little past the arrival so both release and outcome are inside
        end_frame = min(len(frames), arrival + int(0.75 * fps))
        clip, idx = build_clip(end_frame)
        if idx[0] < 0:
            continue

        occl = occlusion_attribution(model, clip, idx, fps, device, span=args.occlusion_span)
        cam = gradcam_attribution(model, clip, idx, fps, device)
        geo = geometric_arrival(release)

        row = {"shot": n, "release_time": shot["release_time"],
               "arrival_time": arrival / fps,
               "geometric_arrival_time": (geo / fps) if geo else None,
               "occlusion": occl.to_dict(), "gradcam": cam.to_dict()}
        results.append(row)

        d_arr = (occl.peak_time - geo / fps) if geo else float("nan")
        d_rel = occl.peak_time - shot["release_time"]
        print(f"{n:>2} {shot['release_time']:>8.2f}s {arrival / fps:>8.2f}s "
              f"| {occl.peak_time:>9.2f}s{occl.concentration:>7.2f} "
              f"| {cam.peak_time:>8.2f}s{cam.concentration:>7.2f} "
              f"| {d_arr:>+8.2f}s{d_rel:>+8.2f}s", flush=True)

    if results:
        clip, idx = build_clip(min(len(frames), shots[0]["window_end_frame"] + int(0.75 * fps)))
        r = sanity_check(lambda m: gradcam_attribution(m, clip, idx, fps, device),
                         model, fresh_model, device)
        print(f"\nGrad-CAM sanity check (model randomisation): r = {r:.3f}")
        print("  r near 1.0 would mean the attribution ignores the learned weights and "
              "must not be trusted.")

        occl_arr = [abs(x["occlusion"]["peak_time"] - x["geometric_arrival_time"])
                    for x in results if x["geometric_arrival_time"]]
        occl_rel = [abs(x["occlusion"]["peak_time"] - x["release_time"]) for x in results]
        conc = [x["occlusion"]["concentration"] for x in results]
        print(f"\nocclusion peak vs geometric ARRIVAL: mean |delta| {np.mean(occl_arr):.2f}s")
        print(f"occlusion peak vs kinematic RELEASE: mean |delta| {np.mean(occl_rel):.2f}s")
        print(f"mean concentration {np.mean(conc):.2f} "
              f"(low means the model used the whole window and no timing is readable)")

    args.out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
