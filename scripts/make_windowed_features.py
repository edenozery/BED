#!/usr/bin/env python3
"""Derive a temporally-windowed feature cache by slicing an existing one.

    python3 scripts/make_windowed_features.py \
        --src data/processed/vit_features --out data/processed/vit_features_ball_windowed

The rim-centered arms confound two changes at once: *where* the crop points (rim vs
ball) and *when* the clip covers (whole clip vs +/-0.5 s on the rim arrival). Rendering a
ball-centered clip restricted to the same window would separate them, but no rendering is
needed -- the cached features are uniformly sampled over the clip, so the window can be
cut directly out of them.

Cached features have `target_frames` rows spanning the whole source clip, so source frame
`f` sits at row `target_frames * f / num_source_frames`. The slice is then resampled back
to `target_frames` rows, exactly as `vit_features.build_vit_feature_cache` does via
`sample_to_length`, so every arm feeds the model the same tensor shape.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from bed.data_prep.rim_boxes import box_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arrivals", type=Path, default=Path("data/processed/rim_arrivals.json"))
    ap.add_argument("--boxes", type=Path, default=Path("shot_detection_cache_basket/boxes"))
    ap.add_argument("--labels-file", type=str, default="labels_made_missed.csv")
    ap.add_argument("--window-sec", type=float, default=0.5)
    ap.add_argument("--offset-sec", type=float, default=0.0,
                    help="Shift the window centre relative to the arrival. Positive looks "
                         "later, i.e. at the outcome (ball through the net vs bouncing away) "
                         "rather than the approach.")
    ap.add_argument("--tail-from-sec", type=float, default=None,
                    help="Take everything from arrival+this to the END of the clip. This is "
                         "the honest parameterisation of what the offset sweep found: the "
                         "winning windows were all clamped at the clip end, so the real "
                         "variable was where the window STARTS, not its width or centre.")
    ap.add_argument("--source-fps", type=float, default=60.0)
    return ap.parse_args()


def source_length(boxes_root: Path, stem: str) -> int:
    """Source frame count, taken from the rim-box cache (one row per source frame)."""
    for class_dir in ("shot_made", "shot_missed"):
        path = box_path(boxes_root, class_dir, stem)
        if path.exists():
            with np.load(path) as data:
                return int(len(data["boxes"]))
    return 0


def main() -> int:
    args = parse_args()
    arrivals = json.loads(args.arrivals.read_text())
    by_stem = {key.split("/")[1]: value for key, value in arrivals.items()}

    rows = (args.src / args.labels_file).read_text().splitlines()
    header, body = rows[0], [r for r in rows[1:] if r.strip()]

    args.out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    kept_rows = []

    for row in body:
        class_dir, stem, label = row.split(",")
        src_path = args.src / class_dir / f"{stem}.npy"
        info = by_stem.get(stem)
        num_source = source_length(args.boxes, stem)
        if not src_path.exists() or info is None or num_source <= 0:
            skipped += 1
            continue

        features = np.load(src_path)
        target = len(features)
        if args.tail_from_sec is not None:
            start = info["arrival_frame"] + args.tail_from_sec * args.source_fps
            lo = int(np.floor(target * max(0.0, start) / num_source))
            hi = target
        else:
            half = args.window_sec * args.source_fps
            centre = info["arrival_frame"] + args.offset_sec * args.source_fps
            lo = int(np.floor(target * max(0.0, centre - half) / num_source))
            hi = int(np.ceil(target * min(num_source, centre + half + 1) / num_source))
        lo, hi = max(0, min(lo, target - 2)), min(target, max(hi, lo + 2))

        window = features[lo:hi]
        # resample back to `target` rows so every arm has an identical tensor shape
        idx = np.linspace(0, len(window) - 1, target).round().astype(int)
        out_dir = args.out / class_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f"{stem}.npy", window[idx].astype(np.float32))
        kept_rows.append(row)
        written += 1

    (args.out / "labels.csv").write_text("\n".join([header] + kept_rows) + "\n")
    manifest = {"stage": "windowed_features", "source": str(args.src),
                "window_sec": args.window_sec, "written": written, "skipped": skipped}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
