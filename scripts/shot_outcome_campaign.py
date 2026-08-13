#!/usr/bin/env python3
"""Made-vs-missed campaign: compare input representations with the frozen-ViT tier.

    python3 scripts/shot_outcome_campaign.py --seeds 5

Trains the ViT-temporal head on cached features from each input representation and
compares them **paired per seed** on one frozen test set.

Protocol, all of it forced by things this project has already got wrong:

* **The clean 2002-clip pool only.** The legacy 1420-clip set is a prefix cut of the
  clip-ID axis where an ID-threshold oracle scores 0.7275 against a 0.5183 majority --
  see CLAUDE.md. Every prior made/missed number came from it.
* **ROC-AUC is primary.** The pool is 63/37, where always-"missed" scores 0.632 accuracy.
* **One frozen test set, drawn before any training**, shared by every arm and seed, so
  arms are comparable and the epoch-selection bias that produced the prototype's 0.9225
  (max of 7 noisy epochs at n_val=284) cannot recur -- epochs are selected on val,
  reported on test.
* **Groups on the union ID axis.** Made and missed share one ID space and 88% of made
  clips have a missed clip within 5 IDs, typically the same possession.
* **Region-stratified accuracy on every run** as a permanent confound detector.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from bed.evaluation.classification import evaluate, format_comparison, stratified_report
from bed.training.common import (
    TrainingConfig,
    fit,
    group_by_id_proximity,
    stratified_group_split,
)
from bed.training.train_vit_temporal import (
    FeatureSequenceDataset,
    TemporalTransformerHead,
    load_feature_cache,
)

#: The ID above which the legacy balanced set contained no missed clips.
ID_REGION_BOUNDARY = 3751
SPLIT_PATH = Path("data/processed/splits/shot_outcome_test.json")

#: name -> (cache dir, labels file). The ball-centered cache is the control: it was
#: built for shot/no-shot with 560 px crops centred on the ball, which is what the
#: rim-centered variants are being tested against.
ARMS: Dict[str, tuple] = {
    "ball_centered": (Path("data/processed/vit_features"), "labels_made_missed.csv"),
    "rim_full": (Path("data/processed/vit_features_rim_full"), "labels.csv"),
    # Diagnostics that separate WHERE the crop points from WHEN the clip covers --
    # the rim arms change both at once, so neither alone is attributable.
    "rim_aligned": (Path("data/processed/vit_features_rim_aligned"), "labels.csv"),
    "ball_windowed": (Path("data/processed/vit_features_ball_windowed"), "labels.csv"),
    # Maximising the rim-centered approach: temporal window length and offset, all
    # derived for free by slicing the rim_full feature cache. A positive offset looks
    # past the arrival at the OUTCOME (through the net vs bouncing away).
    "rim_w075": (Path("data/processed/vit_rim_w075"), "labels.csv"),
    "rim_w100": (Path("data/processed/vit_rim_w100"), "labels.csv"),
    "rim_w150": (Path("data/processed/vit_rim_w150"), "labels.csv"),
    "rim_w075off05": (Path("data/processed/vit_rim_w075off05"), "labels.csv"),
    "rim_w100off075": (Path("data/processed/vit_rim_w100off075"), "labels.csv"),
    # Larger offsets: the sweep showed looking PAST the arrival is worth +0.13, so the
    # decisive evidence is the outcome (through the net vs bouncing away), not the approach.
    "rim_w100off100": (Path("data/processed/vit_rim_w100off100"), "labels.csv"),
    "rim_w100off150": (Path("data/processed/vit_rim_w100off150"), "labels.csv"),
    "rim_w150off100": (Path("data/processed/vit_rim_w150off100"), "labels.csv"),
    "rim_w150off150": (Path("data/processed/vit_rim_w150off150"), "labels.csv"),
    "rim_w200off150": (Path("data/processed/vit_rim_w200off150"), "labels.csv"),
    # Crop size, matched to the ball-centered control's 560 px so the anchor point is
    # the only thing that differs (the first comparison varied both).
    "rim560_full": (Path("data/processed/vit_features_rim560"), "labels.csv"),
    "rim_w150off200": (Path("data/processed/vit_rim_w150off200"), "labels.csv"),
    "rim_w150off250": (Path("data/processed/vit_rim_w150off250"), "labels.csv"),
    "rim_w200off200": (Path("data/processed/vit_rim_w200off200"), "labels.csv"),
    # Clean parameterisation: everything from arrival+X to the clip end.
    "rim_tailm100": (Path("data/processed/vit_rim_tailm100"), "labels.csv"),
    "rim_tailm050": (Path("data/processed/vit_rim_tailm050"), "labels.csv"),
    "rim_tailm025": (Path("data/processed/vit_rim_tailm025"), "labels.csv"),
    "rim_tail000": (Path("data/processed/vit_rim_tail000"), "labels.csv"),
    "rim_tail025": (Path("data/processed/vit_rim_tail025"), "labels.csv"),
    "rim_tail050": (Path("data/processed/vit_rim_tail050"), "labels.csv"),
    # The SAME temporal treatment applied to the ball-centered control. Tuning the
    # window for one arm and not the other would make the comparison meaningless.
    "ball_tailm025": (Path("data/processed/vit_btailm025"), "labels.csv"),
    "ball_tail000": (Path("data/processed/vit_btail000"), "labels.csv"),
    "ball_tail025": (Path("data/processed/vit_btail025"), "labels.csv"),
    # Backbone capacity: vit_small is 4x vit_tiny. If the frozen features are what
    # limits the rim arm, more capacity in the SAME frozen features should not help --
    # which is the prediction being tested.
    "rim_small": (Path("data/processed/vit_small_rim"), "labels.csv"),
    "rim_small_tail": (Path("data/processed/vit_small_rim_tail"), "labels.csv"),
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--arms", type=str, default=None, help="Comma-separated subset of arms")
    ap.add_argument("--out", type=Path, default=Path("outputs/shot_outcome_campaign.json"))
    ap.add_argument("--work", type=Path, default=Path("outputs/shot_outcome"))
    return ap.parse_args()


def clip_id(stem: str) -> int:
    digits = ""
    for ch in stem:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else -1


def load_arm(cache_dir: Path, labels_file: str):
    """Return {stem: feature array} and {stem: label}."""
    features, labels, paths = load_feature_cache(cache_dir, labels_file=labels_file)
    by_stem = {Path(p).stem: features[i] for i, p in enumerate(paths)}
    label_by_stem = {Path(p).stem: int(labels[i]) for i, p in enumerate(paths)}
    return by_stem, label_by_stem


def build_or_load_test_set(stems: Sequence[str], labels: Dict[str, int], fraction: float) -> List[str]:
    """Draw the frozen test set once and persist it.

    Stratified by (label, ID region) so prevalence matches and both regions are present;
    grouped on the union ID axis so a possession never straddles the boundary.
    """
    if SPLIT_PATH.exists():
        saved = json.loads(SPLIT_PATH.read_text())
        if set(saved["test"]) <= set(stems):
            return saved["test"]

    groups = group_by_id_proximity([Path(f"x/{s}.mp4") for s in stems], max_gap=5,
                                   namespace_by_dir=False)
    strata = [(labels[s], clip_id(s) > ID_REGION_BOUNDARY) for s in stems]
    _, test = stratified_group_split(list(stems), groups, strata, fraction, seed=1234)

    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps({
        "test": sorted(test),
        "test_fraction": fraction,
        "seed": 1234,
        "id_region_boundary": ID_REGION_BOUNDARY,
        "note": "frozen test set; drawn once before any training, shared by all arms",
    }, indent=1))
    return sorted(test)


@torch.no_grad()
def predict(model, features: np.ndarray, device) -> np.ndarray:
    model.eval()
    loader = DataLoader(FeatureSequenceDataset(features, np.zeros(len(features), dtype=np.int64)),
                        batch_size=64, shuffle=False)
    out = []
    for x, _ in loader:
        out.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def run_arm(name, cache_dir, labels_file, test_stems, args) -> dict:
    from bed.common.config import resolve_device

    by_stem, label_by_stem = load_arm(cache_dir, labels_file)
    available = [s for s in by_stem if s in label_by_stem]
    test = [s for s in test_stems if s in by_stem]
    pool = sorted(set(available) - set(test))

    groups = group_by_id_proximity([Path(f"x/{s}.mp4") for s in pool], max_gap=5,
                                   namespace_by_dir=False)
    strata = [(label_by_stem[s], clip_id(s) > ID_REGION_BOUNDARY) for s in pool]

    x_test = np.stack([by_stem[s] for s in test])
    y_test = np.array([label_by_stem[s] for s in test])
    regions = np.array([clip_id(s) > ID_REGION_BOUNDARY for s in test])
    device = torch.device(resolve_device(None))

    print(f"\n=== {name}: {len(pool)} train+val, {len(test)} test "
          f"(test prevalence {y_test.mean():.3f})", flush=True)

    per_seed = []
    for seed in range(args.seeds):
        train_stems, val_stems = stratified_group_split(pool, groups, strata,
                                                        args.val_fraction, seed=seed)
        x_train = np.stack([by_stem[s] for s in train_stems])
        y_train = np.array([label_by_stem[s] for s in train_stems])
        x_val = np.stack([by_stem[s] for s in val_stems])
        y_val = np.array([label_by_stem[s] for s in val_stems])

        model = TemporalTransformerHead(
            feature_dim=x_train.shape[-1], num_layers=4, nhead=8, dropout=0.1,
            max_T=max(360, x_train.shape[1]),
        )
        # label_smoothing 0.1 + lr 1e-4 is the one interaction CLAUDE.md found real
        # on the sibling task (+0.0079, 5/5 seeds); carried forward, not re-searched.
        config = TrainingConfig(
            epochs=args.epochs, batch_size=32, lr=1e-4, label_smoothing=0.1,
            seed=seed, early_stopping_patience=args.patience, monitor="val_auc",
        )
        result = fit(model, FeatureSequenceDataset(x_train, y_train),
                     FeatureSequenceDataset(x_val, y_val), config,
                     args.work / name / f"s{seed}", device=str(device))

        state = torch.load(args.work / name / f"s{seed}" / "best_model.pt",
                           map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        model.to(device)

        probs = predict(model, x_test, device)
        report = evaluate(y_test, probs)
        by_region = stratified_report(y_test, probs, regions)
        gap = abs(by_region["True"].accuracy - by_region["False"].accuracy) if len(by_region) == 2 else float("nan")

        per_seed.append({
            "seed": seed,
            "val_auc": result["best_val_acc"],
            "test": report.to_dict(),
            "region_gap": gap,
        })
        print(f"  seed {seed}: val_auc {result['best_val_acc']:.4f} | test {report} | "
              f"region gap {gap:.3f}", flush=True)

    aucs = [r["test"]["roc_auc"] for r in per_seed]
    print(f"  {name}: test AUC {np.mean(aucs):.4f} +/- {np.std(aucs, ddof=1) if len(aucs) > 1 else 0:.4f}",
          flush=True)
    return {"arm": name, "cache": str(cache_dir), "n_test": len(test), "seeds": per_seed}


def main() -> int:
    logging.disable(logging.INFO)
    args = parse_args()
    arms = {k: v for k, v in ARMS.items()
            if args.arms is None or k in args.arms.split(",")}
    missing = [k for k, (d, _) in arms.items() if not d.exists()]
    if missing:
        raise SystemExit(f"missing feature caches for: {missing}")

    # the test set must be drawn from clips every arm has, or arms are not comparable
    shared = None
    labels: Dict[str, int] = {}
    for _name, (cache, labels_file) in arms.items():
        by_stem, label_by_stem = load_arm(cache, labels_file)
        labels.update(label_by_stem)
        shared = set(by_stem) if shared is None else (shared & set(by_stem))
    shared_stems = sorted(shared)
    print(f"{len(shared_stems)} clips shared by all arms "
          f"({sum(labels[s] for s in shared_stems)} made)", flush=True)

    test_stems = build_or_load_test_set(shared_stems, labels, args.test_fraction)
    print(f"frozen test set: {len(test_stems)} clips -> {SPLIT_PATH}", flush=True)

    results = {name: run_arm(name, cache, labels_file, test_stems, args)
               for name, (cache, labels_file) in arms.items()}

    print("\n=== paired comparison (test ROC-AUC, per seed) ===", flush=True)
    names = list(results)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            xs = [s["test"]["roc_auc"] for s in results[a]["seeds"]]
            ys = [s["test"]["roc_auc"] for s in results[b]["seeds"]]
            print("  " + format_comparison(a, xs, b, ys), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
