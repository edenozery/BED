#!/usr/bin/env python3
"""End-to-end SlowFast on rim-centered clips, on the campaign's frozen test set.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/slowfast_rim.py \
        --clips data/processed/rim_clips_tail --name rim_tail --seeds 3

Why this exists rather than `bed train slowfast`: `train_video_clip_model` draws its own
split, so its numbers would not be comparable with the frozen-ViT tier. This mirrors
`shot_outcome_campaign.py` exactly -- same frozen 316-clip test set, same stratified
grouped splits on the union ID axis, same AUC-selected epoch, reported on test.

**The hypothesis being tested.** Rim-centered input plateaus at ~0.75 with a frozen ViT
while ball-centered reaches 0.84. Frozen ImageNet features are one global vector per
frame, and in a rim crop the ball is ~14 px -- 0.4% of the image -- so it plausibly does
not survive pooling. A ball-centered crop keeps the ball at the centre of every frame, so
even a global feature encodes it. If that asymmetry is the cause, training end to end
should help the rim arm disproportionately. If rim stays ~10 points behind here too, the
anchor itself is the limitation, not the representation.

Clips are pre-decoded once to a uint8 tensor cache (~1.2 MB/clip). `RimClipDataset`
re-decodes video on every `__getitem__`, which at ~14 epochs x 3 seeds x 2 configs would
mean decoding the dataset ~84 times.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD, read_clip
from bed.evaluation.classification import evaluate, stratified_report
from bed.training.common import TrainingConfig, fit, group_by_id_proximity, stratified_group_split
from bed.training.train_video_clip import build_model

SPLIT_PATH = Path("data/processed/splits/shot_outcome_test.json")
ID_REGION_BOUNDARY = 3751


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="First seed. Lets extra seeds be added to an existing "
                         "run without retraining the ones already done.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--resize", type=int, default=112)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--hflip", action="store_true",
                    help="Horizontal-flip augmentation. Made/missed is genuinely "
                         "flip-invariant and no pixel augmentation exists in the repo yet.")
    ap.add_argument("--cache", type=Path, default=None, help="Tensor cache dir")
    ap.add_argument("--work", type=Path, default=Path("outputs/slowfast_rim"))
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args()


def clip_id(stem: str) -> int:
    digits = ""
    for ch in stem:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else -1


def predecode(clips_root: Path, cache_dir: Path, num_frames: int, resize: int,
              class_dirs=(("made", 1), ("missed", 0))) -> dict:
    """Decode every clip once to a uint8 (T, H, W, 3) array on disk. Resumable."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    todo = []
    for class_dir, label in class_dirs:
        for clip in sorted((clips_root / class_dir).glob("*.mp4")):
            out = cache_dir / f"{clip.stem}.npy"
            index[clip.stem] = (out, label)
            if not out.exists():
                todo.append((clip, out))

    if todo:
        print(f"    pre-decoding {len(todo)} clips -> {cache_dir}", flush=True)
        for n, (clip, out) in enumerate(todo, 1):
            frames = read_clip(clip, num_frames=num_frames, resize=resize, normalize=False)
            # read_clip returns (T,3,H,W) in 0..1; store uint8 HWC to keep the cache small
            arr = (frames.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
            np.save(out, arr)
            if n % 250 == 0:
                print(f"      {n}/{len(todo)}", flush=True)
    return index


class CachedClipDataset(Dataset):
    def __init__(self, items, train: bool = False, hflip: bool = False, seed: int = 0):
        self.items = list(items)
        self.train = train
        self.hflip = hflip
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        arr = np.load(path)
        if self.train and self.hflip and self.rng.random() < 0.5:
            arr = arr[:, :, ::-1, :]
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255.0
        return (x - IMAGENET_MEAN) / IMAGENET_STD, int(label)


@torch.no_grad()
def predict(model, dataset, device, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        out.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    from bed.common.config import resolve_device

    args = parse_args()
    cache_dir = args.cache or Path(f"data/processed/tensor_cache/{args.clips.name}_{args.num_frames}f{args.resize}")
    index = predecode(args.clips, cache_dir, args.num_frames, args.resize)

    test_stems = [s for s in json.loads(SPLIT_PATH.read_text())["test"] if s in index]
    pool = sorted(set(index) - set(test_stems))
    groups = group_by_id_proximity([Path(f"x/{s}.mp4") for s in pool], max_gap=5, namespace_by_dir=False)
    strata = [(index[s][1], clip_id(s) > ID_REGION_BOUNDARY) for s in pool]

    test_items = [index[s] for s in test_stems]
    y_test = np.array([lbl for _p, lbl in test_items])
    regions = np.array([clip_id(s) > ID_REGION_BOUNDARY for s in test_stems])
    device = torch.device(resolve_device(None))

    print(f"\n=== SlowFast {args.name}: {len(pool)} train+val, {len(test_stems)} test "
          f"(prevalence {y_test.mean():.3f}) | hflip={args.hflip}", flush=True)

    per_seed = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        train_stems, val_stems = stratified_group_split(pool, groups, strata, args.val_fraction, seed=seed)
        train_ds = CachedClipDataset([index[s] for s in train_stems], train=True,
                                     hflip=args.hflip, seed=seed)
        val_ds = CachedClipDataset([index[s] for s in val_stems])

        model = build_model("slowfast", num_frames=args.num_frames, num_classes=2)
        config = TrainingConfig(
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            label_smoothing=0.1, seed=seed, early_stopping_patience=args.patience,
            monitor="val_auc",
            model_config={"arch": "slowfast", "num_frames": args.num_frames,
                          "fast_frames": args.num_frames, "resize": args.resize,
                          "num_classes": 2, "input": args.name, "hflip": args.hflip},
        )
        out_dir = args.work / args.name / f"s{seed}"
        result = fit(model, train_ds, val_ds, config, out_dir, device=str(device))

        state = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.to(device)
        probs = predict(model, CachedClipDataset(test_items), device, args.batch_size)
        report = evaluate(y_test, probs)
        by_region = stratified_report(y_test, probs, regions)
        gap = (abs(by_region["True"].accuracy - by_region["False"].accuracy)
               if len(by_region) == 2 else float("nan"))

        np.save(out_dir / "test_probs.npy", probs)
        per_seed.append({"seed": seed, "val_auc": result["best_val_acc"],
                         "test": report.to_dict(), "region_gap": gap})
        print(f"  seed {seed}: val_auc {result['best_val_acc']:.4f} | test {report} | "
              f"region gap {gap:.3f}", flush=True)

    aucs = [r["test"]["roc_auc"] for r in per_seed]
    sd = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0
    print(f"  {args.name}: test AUC {np.mean(aucs):.4f} +/- {sd:.4f}", flush=True)

    out = args.out or Path(f"outputs/slowfast_{args.name}_s{args.seed_start}.json"
                           if args.seed_start else f"outputs/slowfast_{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"name": args.name, "clips": str(args.clips),
                               "hflip": args.hflip, "seeds": per_seed}, indent=1))
    print(f"  wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
