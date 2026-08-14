#!/usr/bin/env python3
"""Train SlowFast on the release-aligned clips: shooting motion, not the ball at the rim.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/train_release_model.py --seeds 3

The deployed shot classifier decides from the ball arriving at the hoop -- shown three
independent ways (masked-span AUC 0.990 vs 0.992 unmasked; occlusion attribution peaking
0.74 s from the rim arrival vs 1.61 s from the release; a masked scan whose peaks sit at
the rim). This trains on clips built so that cue is *absent*: 1.5 s centred on the
release, ending 0.75 s after it, with every kept clip's ball flight longer than that tail
so the rim event falls outside the clip.

Uses the frozen train/val/test split drawn before any training, epoch selected on
validation AUC, reported on test, multiple seeds -- the protocol that made the made/missed
numbers trustworthy.

Note the temporal density is much higher than the 5 s clips: 32 samples over 1.5 s is
21 Hz against 6.4 Hz, which is the point -- a shooting motion needs resolution the old
sampling could not provide.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bed.evaluation.classification import evaluate
from bed.training.common import TrainingConfig, fit
from bed.training.train_video_clip import build_model
from scripts.slowfast_rim import CachedClipDataset, predecode, predict


class BallMaskedDataset(CachedClipDataset):
    """CachedClipDataset with the centre of every frame blanked.

    The rendering crop is ball-centred, so a disc at the frame centre is exactly the ball
    (plus a little context). Training on this asks whether the model can still tell a shot
    from ordinary play WITHOUT seeing the ball -- which is the question the release-aligned
    dataset was built to answer.
    """

    def __init__(self, items, radius: int, **kwargs):
        super().__init__(items, **kwargs)
        self.radius = radius

    def __getitem__(self, idx):
        x, label = super().__getitem__(idx)
        if self.radius > 0:
            _t, _c, h, w = x.shape
            yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            disc = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= self.radius ** 2
            x[:, :, disc] = 0.0
        return x, label

CLIPS = Path("data/processed/release_clips")
SPLIT = Path("data/processed/splits/release_clips_split.json")
CLASS_DIRS = (("shot", 1), ("no_shot", 0))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--resize", type=int, default=112)
    ap.add_argument("--mask-ball-px", type=int, default=0,
                    help="Blank a disc of this radius at the frame centre. The crop tracks "
                         "the ball, so the ball is ALWAYS at the centre and this removes it "
                         "specifically. If accuracy survives, the model is using the "
                         "shooter; if it collapses, it was reading the ball.")
    ap.add_argument("--hflip", action="store_true",
                    help="Horizontal-flip augmentation; a shooting motion is flip-invariant")
    ap.add_argument("--work", type=Path, default=Path("outputs/release_model"))
    ap.add_argument("--out", type=Path, default=Path("outputs/release_model.json"))
    return ap.parse_args()


def main() -> int:
    from bed.common.config import resolve_device

    args = parse_args()
    device = torch.device(resolve_device(None))
    cache = Path(f"data/processed/tensor_cache/release_{args.num_frames}f{args.resize}")
    index = predecode(CLIPS, cache, args.num_frames, args.resize, CLASS_DIRS)

    split = json.loads(SPLIT.read_text())
    def items(names):
        out = []
        for key in names:
            stem = key.split("/")[1]
            if stem in index:
                out.append(index[stem])
        return out

    train_items, val_items, test_items = (items(split[k]) for k in ("train", "val", "test"))
    y_test = np.array([lbl for _p, lbl in test_items])
    print(f"\ntrain {len(train_items)} / val {len(val_items)} / test {len(test_items)}"
          f"   test prevalence {y_test.mean():.3f}", flush=True)
    print(f"{args.num_frames} samples over 1.5s = {args.num_frames / 1.5:.1f} Hz "
          f"(the 5s clips gave 6.4 Hz)\n", flush=True)

    per_seed = []
    for seed in range(args.seeds):
        model = build_model("slowfast", num_frames=args.num_frames, num_classes=2)
        config = TrainingConfig(
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            label_smoothing=0.1, seed=seed, early_stopping_patience=args.patience,
            monitor="val_auc",
            model_config={"arch": "slowfast", "num_frames": args.num_frames,
                          "fast_frames": args.num_frames, "resize": args.resize,
                          "num_classes": 2, "task": "shot_vs_no_shot_release_aligned",
                          "clip_sec": 1.5, "release_at_sec": 0.75, "hflip": args.hflip},
        )
        out_dir = args.work / f"s{seed}"
        def wrap(items, **kw):
            if args.mask_ball_px > 0:
                return BallMaskedDataset(items, args.mask_ball_px, **kw)
            return CachedClipDataset(items, **kw)

        result = fit(model, wrap(train_items, train=True, hflip=args.hflip, seed=seed),
                     wrap(val_items), config, out_dir, device=str(device))

        state = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.to(device)
        probs = predict(model, wrap(test_items), device, args.batch_size)
        report = evaluate(y_test, probs)
        np.save(out_dir / "test_probs.npy", probs)
        per_seed.append({"seed": seed, "val_auc": result["best_val_acc"],
                         "test": report.to_dict()})
        print(f"  seed {seed}: val_auc {result['best_val_acc']:.4f} | test {report}", flush=True)

    aucs = [r["test"]["roc_auc"] for r in per_seed]
    accs = [r["test"]["accuracy"] for r in per_seed]
    sd = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
    print(f"\ntest AUC {np.mean(aucs):.4f} +/- {sd:.4f}   accuracy {np.mean(accs):.4f}")
    args.out.write_text(json.dumps({"seeds": per_seed, "hflip": args.hflip}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
