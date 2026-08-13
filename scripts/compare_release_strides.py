#!/usr/bin/env python3
"""Compare sliding-window strides for timing the shot release.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/compare_release_strides.py

The release is timed from the rising edge of the shot/no-shot curve as the window's
trailing edge crosses the shot. Stride sets the resolution of that curve, so the question
is how fine it needs to be before the answer stops changing.

Coarser strides are derived by subsampling the cached stride-2 windows -- the window
*length* is unchanged, only how densely they are sampled -- so most of this sweep costs
nothing. Only a stride finer than the cache requires new inference.

There is no labelled release frame in this repo, so "better" cannot mean "closer to
truth". Three things are reported instead:

* **edge strength** -- how decisively the curve steps. A weak edge means the classifier
  was saturated or noisy and the estimate is meaningless whatever the stride.
* **agreement with the kinematic estimate** -- an independent method sharing no inputs,
  so agreement is real corroboration even though neither is validated.
* **stability across strides** -- an estimate that moves a lot as stride changes is being
  driven by noise, not by a real transition.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bed.shot_classification.localize import release_from_window_edge


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, default=Path("outputs/window_release.json"))
    ap.add_argument("--cache", type=Path,
                    default=Path("outputs/cache/finals2025_0-2013_c0.1/windows_s0.1.json"))
    ap.add_argument("--fine-cache", type=Path, default=None,
                    help="Optional finer-stride window cache to include")
    ap.add_argument("--strides", type=str, default="1,2,4,6,8,15",
                    help="Stride in FRAMES. Values below the cache stride need --fine-cache.")
    ap.add_argument("--out", type=Path, default=Path("outputs/release_stride_sweep.json"))
    return ap.parse_args()


class W:
    """Minimal stand-in for ShotResult -- release_from_window_edge only reads two fields."""

    def __init__(self, start_frame, end_frame, shot_prob):
        self.start_frame, self.end_frame, self.shot_prob = start_frame, end_frame, shot_prob


def load_windows(path: Path):
    return [W(r["start_frame"], r["end_frame"], r["shot_prob"]) for r in json.loads(path.read_text())]


def main() -> int:
    args = parse_args()
    events = json.loads(args.events.read_text())
    fps = events["fps"]
    shots = events["shots"]

    base = load_windows(args.cache)
    base_stride = int(np.median(np.diff(sorted(w.end_frame for w in base))))
    pools = {}
    for stride in [int(v) for v in args.strides.split(",")]:
        if stride >= base_stride and stride % base_stride == 0:
            keep = stride // base_stride
            pools[stride] = sorted(base, key=lambda w: w.end_frame)[::keep]
        elif args.fine_cache and args.fine_cache.exists():
            fine = load_windows(args.fine_cache)
            fine_stride = int(np.median(np.diff(sorted(w.end_frame for w in fine))))
            if stride >= fine_stride and stride % fine_stride == 0:
                pools[stride] = sorted(fine, key=lambda w: w.end_frame)[::stride // fine_stride]
        if stride not in pools:
            print(f"  (skipping stride {stride}: needs a finer window cache)")

    results = {}
    print(f"\n{'shot':<6}{'kinematic':>11}" + "".join(f"{s / fps:>9.3f}s" for s in sorted(pools)))
    print(f"{'':<6}{'':>11}" + "".join(f"{'(' + str(s) + 'f)':>10}" for s in sorted(pools)))
    for n, shot in enumerate(shots, 1):
        row, cells = {}, ""
        for stride in sorted(pools):
            found = release_from_window_edge(pools[stride], shot["window_end_frame"], fps)
            if found is None:
                cells += f"{'-':>10}"
                continue
            frame, strength, _curve, _edges = found
            row[stride] = {"release_time": frame / fps, "edge_strength": strength,
                           "delta": (frame - shot["release_frame"]) / fps}
            cells += f"{frame / fps:>7.2f}s" + ("*" if strength >= 0.3 else " ") + " "
        results[n] = row
        print(f"#{n:<5}{shot['release_time']:>10.2f}s{cells}")
    print("  * = edge_strength >= 0.30 (a real step; unmarked values came from a flat or "
          "noisy curve)")

    print(f"\n{'stride':<10}{'mean edge':>11}{'usable':>9}{'mean|delta|':>13}{'spread':>9}")
    for stride in sorted(pools):
        rows = [r[stride] for r in results.values() if stride in r]
        if not rows:
            continue
        usable = [r for r in rows if r["edge_strength"] >= 0.3]
        deltas = [abs(r["delta"]) for r in usable] or [float("nan")]
        # how far each shot's estimate moves relative to the finest stride available
        finest = min(pools)
        spread = [abs(results[n][stride]["release_time"] - results[n][finest]["release_time"])
                  for n in results if stride in results[n] and finest in results[n]]
        print(f"{stride / fps:>7.3f}s  {np.mean([r['edge_strength'] for r in rows]):>10.3f}"
              f"{len(usable):>8}/{len(rows)}{np.nanmean(deltas):>12.2f}s"
              f"{np.mean(spread) if spread else 0:>8.2f}s")

    args.out.write_text(json.dumps(
        {str(k): {str(s): v for s, v in r.items()} for k, r in results.items()}, indent=1))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
