#!/usr/bin/env python3
"""Time each detected shot by sliding a short VISIBLE span inside a fixed 5 s window.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/masked_span_timing.py --render out.mp4

The model always receives its trained 5 s / 32-frame window; only a contiguous span of it
is real video and the rest is masked. Slide that span and record P(shot) per position.
Validated on labelled clips first: a 2 s visible span reaches AUC 0.990 against 0.992 for
the unmasked window, so the model needs only ~2 s and the peak position is meaningful.

**Turning the curve into a time.** If the event is at t, every span containing t scores
high -- i.e. spans with start in [t - span, t]. Those high-scoring positions form an
interval whose midpoint is t - span/2, so the *centre* of the plateau recovers t. Three
estimators, increasing sharpness:

* ``argmax``       centre of the best-scoring span. Coarse: limited by stride and span width.
* ``centroid``     probability-weighted mean of span centres. Sub-stride resolution, and the
                   natural estimator given the plateau argument above.
* ``intersection`` midpoint of the overlap of all spans scoring above a fraction of the
                   peak. Every one of them contains the event, so the event is in their
                   intersection -- tighter than the span width when the plateau is narrow.

Precision is bounded by how fast P falls as the span slides off the event. A 1 s span
already scores AUC 0.972, so spans that barely contain the event still score high, which
widens the plateau. Hence both 2.0 s and 1.0 s are run.

Validated against two independent references the pipeline already computes: the kinematic
release (ball trajectory) and the geometric rim arrival (ball track vs rim detection).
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
    ap.add_argument("--spans", type=str, default="2.0,1.0")
    ap.add_argument("--stride-sec", type=float, default=0.25)
    ap.add_argument("--window-sec", type=float, default=5.0)
    ap.add_argument("--fill", type=str, default="black")
    ap.add_argument("--high-frac", type=float, default=0.8,
                    help="Spans scoring above this fraction of the peak count as 'high'")
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/masked_span_timing.json"))
    return ap.parse_args()


def estimators(probs, centres, span_sec, high_frac):
    """argmax / centroid / intersection estimates of the event time, in seconds."""
    p = np.asarray(probs, dtype=float)
    c = np.asarray(centres, dtype=float)
    best = float(c[int(np.argmax(p))])

    weights = np.clip(p - p.min(), 0, None)
    centroid = float((weights * c).sum() / weights.sum()) if weights.sum() > 0 else best

    high = p >= high_frac * p.max()
    if high.any():
        starts = c[high] - span_sec / 2.0
        lo, hi = float(starts.max()), float(starts.min() + span_sec)
        intersection = (lo + hi) / 2.0 if hi >= lo else best
    else:
        intersection = best
    return best, centroid, intersection


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.registry import ModelRegistry
    from bed.common.video_io import VideoReader
    from bed.data_prep.embeddings import crop_ball_context
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.shot_classification.attribution import masked_span_probs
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
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device).eval()

    samples_per_sec = num_frames / args.window_sec

    def build_clip(end_frame):
        span = int(args.window_sec * fps)
        idx = [int(np.clip(round(v), 0, len(frames) - 1))
               for v in np.linspace(end_frame - span, end_frame - 1, num_frames)]
        last, crops = None, []
        for i in idx:
            if track[i] is not None:
                last = track[i]
            crops.append(crop_ball_context(frames[i], last, out_size=resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        x = x[:, [2, 1, 0]]
        return (x - IMAGENET_MEAN) / IMAGENET_STD, idx

    def geometric_arrival(release):
        best = (None, 1e9)
        for f in range(release, min(release + int(4 * fps), len(frames))):
            det = track[f]
            if det is None:
                continue
            nearest = min(rim_frames, key=lambda x: abs(x - f))
            if abs(nearest - f) > 30:
                continue
            d = float(np.hypot(det.center[0] - rim[nearest][0], det.center[1] - rim[nearest][1]))
            if d < best[1]:
                best = (f, d)
        return best[0]

    spans = [float(v) for v in args.spans.split(",")]
    stride_frames = max(1, int(round(args.stride_sec * samples_per_sec)))
    results = []
    print(f"window {args.window_sec}s, fill={args.fill}, stride {args.stride_sec}s "
          f"({stride_frames} samples)\n", flush=True)

    for span_sec in spans:
        visible = max(1, int(round(span_sec * samples_per_sec)))
        print(f"=== visible span {span_sec}s ({visible} samples) ===", flush=True)
        print(f"{'#':>2} {'release':>9} {'arrival':>9} | {'argmax':>8}{'centr':>8}{'inter':>8} "
              f"| {'d(arr)':>8}{'d(rel)':>8}", flush=True)
        for n, shot in enumerate(shots, 1):
            arrival = shot["window_end_frame"]
            end_frame = min(len(frames), arrival + int(0.75 * fps))
            clip, idx = build_clip(end_frame)
            probs = masked_span_probs(model, clip, device, visible, stride_frames, args.fill)
            starts = list(range(0, num_frames - visible + 1, stride_frames)) or [0]
            # centre of each visible span, in source-frame time
            centres = [(idx[s] + idx[min(s + visible - 1, num_frames - 1)]) / 2.0 / fps
                       for s in starts]
            best, centroid, inter = estimators(probs, centres, span_sec, args.high_frac)
            geo = geometric_arrival(shot["release_frame"])
            geo_t = geo / fps if geo else float("nan")
            results.append({"shot": n, "span_sec": span_sec,
                            "release_time": shot["release_time"], "arrival_time": geo_t,
                            "argmax": best, "centroid": centroid, "intersection": inter,
                            "probs": [round(p, 4) for p in probs],
                            "centres": [round(c, 3) for c in centres]})
            print(f"{n:>2} {shot['release_time']:>8.2f}s {geo_t:>8.2f}s "
                  f"| {best:>7.2f}s{centroid:>7.2f}s{inter:>7.2f}s "
                  f"| {centroid - geo_t:>+7.2f}s{centroid - shot['release_time']:>+7.2f}s",
                  flush=True)

        rows = [r for r in results if r["span_sec"] == span_sec]
        for name in ("argmax", "centroid", "intersection"):
            d_arr = [abs(r[name] - r["arrival_time"]) for r in rows if not np.isnan(r["arrival_time"])]
            d_rel = [abs(r[name] - r["release_time"]) for r in rows]
            print(f"   {name:<13} vs arrival {np.mean(d_arr):.2f}s   "
                  f"vs release {np.mean(d_rel):.2f}s", flush=True)
        print(flush=True)

    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")

    if args.render:
        render(args, frames, track, shots, results, fps, spans[0])
    return 0


KINEMATIC = (0, 165, 255)     # orange
SPAN_EST = (255, 120, 255)    # pink -- the masked-span centroid
ARRIVAL = (0, 255, 255)       # yellow
BALL = (0, 255, 0)


def render(args, frames, track, shots, results, fps, span_sec):
    """Overlay the three timing estimates and plot the masked-span curves in the strip."""
    import cv2

    height, width = frames[0].shape[:2]
    args.render.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    rows = [r for r in results if r["span_sec"] == span_sec]
    flash = int(0.5 * fps)
    total = len(frames)
    strip_y, strip_h = height - 96, 76

    def label(canvas, text, org, colour, scale=1.0, thickness=2, pad=8):
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x, y = org
        cv2.rectangle(canvas, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), (0, 0, 0), -1)
        cv2.rectangle(canvas, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), colour, 2)
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)

    for i, frame in enumerate(frames):
        canvas = frame.copy()
        t = i / fps

        det = track[i]
        if det is not None:
            cx, cy = (int(v) for v in det.center)
            cv2.circle(canvas, (cx, cy), 30, BALL, 3)

        for r in rows:
            for value, colour, name in ((r["release_time"], KINEMATIC, "RELEASE (kinematic)"),
                                        (r["centroid"], SPAN_EST, f"RELEASE ({span_sec:.0f}s masked span)"),
                                        (r["arrival_time"], ARRIVAL, "RIM ARRIVAL (geometric)")):
                if value is None or np.isnan(value):
                    continue
                if 0 <= i - int(value * fps) < flash:
                    cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), colour, 6)
                    y = {KINEMATIC: 150, SPAN_EST: 235, ARRIVAL: 320}[colour]
                    label(canvas, f"#{r['shot']}  {name}", (60, y), colour, 1.2, 3)

        # strip: global timeline, per-shot masked-span curves, and the estimates
        cv2.rectangle(canvas, (0, strip_y), (width, height), (0, 0, 0), -1)
        for r in rows:
            centres, probs = r["centres"], r["probs"]
            pts = [(int(c * width / (total / fps)),
                    int(strip_y + strip_h * (1 - p))) for c, p in zip(centres, probs)]
            for a, b in zip(pts, pts[1:]):
                cv2.line(canvas, a, b, (190, 190, 190), 2)
            for pt in pts:
                cv2.circle(canvas, pt, 2, (230, 230, 230), -1)
            for value, colour in ((r["release_time"], KINEMATIC),
                                  (r["centroid"], SPAN_EST),
                                  (r["arrival_time"], ARRIVAL)):
                if value is None or np.isnan(value):
                    continue
                x = int(value * width / (total / fps))
                cv2.line(canvas, (x, strip_y), (x, height), colour, 2)
        cv2.line(canvas, (int(i * width / total), strip_y), (int(i * width / total), height),
                 (255, 255, 255), 1)

        cv2.rectangle(canvas, (0, 0), (width, 60), (0, 0, 0), -1)
        cv2.putText(canvas, f"frame {i}  t={t:6.2f}s", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for j, (text, colour) in enumerate([("kinematic release", KINEMATIC),
                                            (f"{span_sec:.0f}s masked-span release", SPAN_EST),
                                            ("geometric rim arrival", ARRIVAL),
                                            ("grey curve = P(shot) vs visible-span position", (190, 190, 190))]):
            cv2.putText(canvas, text, (20 + j * 430, height - 106),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        writer.write(canvas)
    writer.release()
    print(f"wrote {args.render}")


if __name__ == "__main__":
    raise SystemExit(main())
