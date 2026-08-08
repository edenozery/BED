#!/usr/bin/env python3
"""Search for the best frozen-ViT configuration on cached features.

Cheap because the backbone is frozen and cached: a trial is seconds, so a broad
search is affordable where it would be impossible end-to-end.

Everything is scored on the same clip-ID grouped split with the same seeds, and
reported as PAIRED per-seed differences against a baseline. Unpaired means hid a
real 1.5-point effect earlier in this project -- split variance (sd ~0.010) swamps
differences whose own variance is ~0.003.
"""
from __future__ import annotations

import argparse, json, statistics as st, time
from pathlib import Path

import numpy as np
import torch

from bed.training.augment import AugmentConfig, AugmentedFeatureDataset, mixup_collate
from bed.training.common import TrainingConfig, fit, group_by_id_proximity, group_shuffle_split
from bed.training.train_vit_temporal import TemporalTransformerHead, load_feature_cache

SEEDS = (0, 1, 2)


def run(features, labels, groups, *, frames=None, layers=4, nhead=8, dropout=0.1,
        lr=3e-4, wd=1e-3, batch=32, epochs=30, patience=8, label_smoothing=0.0,
        aug=None, mixup=0.0, seeds=SEEDS, out=Path("/tmp/vit_campaign")):
    """Train one configuration across seeds; return the per-seed accuracies."""
    f = features
    if frames and frames != f.shape[1]:
        f = f[:, np.linspace(0, f.shape[1] - 1, frames).astype(int), :]

    accs = []
    for seed in seeds:
        tr, va = group_shuffle_split(list(range(len(labels))), groups, 0.2, seed=seed)
        model = TemporalTransformerHead(feature_dim=f.shape[-1], nhead=nhead,
                                        num_layers=layers, dropout=dropout,
                                        max_T=max(64, f.shape[1]))
        r = fit(
            model,
            AugmentedFeatureDataset(f[tr], labels[tr], aug, train=True, seed=seed),
            AugmentedFeatureDataset(f[va], labels[va], None, train=False),
            TrainingConfig(epochs=epochs, batch_size=batch, lr=lr, weight_decay=wd,
                           label_smoothing=label_smoothing, val_split=0.2, seed=seed,
                           early_stopping_patience=patience),
            out / f"s{seed}",
            collate_fn=mixup_collate(mixup) if mixup > 0 else None,
        )
        accs.append(r["best_val_acc"])
    return accs


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = st.mean(d)
    s = st.stdev(d) if len(d) > 1 else 0.0
    t = m / (s / len(d) ** 0.5) if s else float("inf")
    return m, t, sum(1 for x in d if x > 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/processed/vit_features"))
    ap.add_argument("--out", type=Path, default=Path("outputs/vit_campaign.json"))
    args = ap.parse_args()

    import logging
    logging.disable(logging.INFO)

    features, labels, paths = load_feature_cache(args.cache)
    groups = group_by_id_proximity(paths, max_gap=5)
    print(f"{len(labels)} clips, {features.shape[1]} frames, {features.shape[-1]}-D, "
          f"{len(set(groups))} groups\n", flush=True)

    results = {}

    def trial(name, **kw):
        t0 = time.time()
        accs = run(features, labels, groups, out=Path("/tmp/vc") / name.replace(" ", "_"), **kw)
        results[name] = accs
        base = results.get("baseline")
        extra = ""
        if base and name != "baseline":
            m, t, w = paired(accs, base)
            extra = f"  | vs baseline {m:+.4f} (t={t:.1f}, {w}/3)"
        print(f"{name:<38} {st.mean(accs):.4f} +/- {st.pstdev(accs):.4f}"
              f"  [{' '.join(f'{a:.4f}' for a in accs)}]  {time.time()-t0:.0f}s{extra}", flush=True)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)

    # reference point: the configuration already measured at 0.9066
    trial("baseline", layers=4, dropout=0.1, lr=3e-4)

    # --- regularisation: the diagnosis is memorisation, so this is the main lever
    trial("aug: temporal crop 0.2", aug=AugmentConfig(temporal_crop=0.2))
    trial("aug: frame dropout 0.1", aug=AugmentConfig(frame_dropout=0.1))
    trial("aug: noise 0.05", aug=AugmentConfig(feature_noise=0.05))
    trial("aug: crop+dropout+noise", aug=AugmentConfig(0.2, 0.1, 0.05))
    trial("mixup 0.4", mixup=0.4)
    trial("mixup 0.4 + crop/dropout", aug=AugmentConfig(0.2, 0.1, 0.0), mixup=0.4)
    trial("label smoothing 0.1", label_smoothing=0.1)
    trial("dropout 0.3", dropout=0.3)
    trial("weight decay 1e-2", wd=1e-2)

    # --- capacity
    trial("layers 2", layers=2)
    trial("layers 6", layers=6)
    trial("nhead 4", nhead=4)

    # --- optimisation
    trial("lr 1e-4", lr=1e-4)
    trial("lr 1e-3", lr=1e-3)
    trial("batch 16", batch=16)

    print("\n=== ranked ===")
    for name, accs in sorted(results.items(), key=lambda kv: -st.mean(kv[1])):
        print(f"  {st.mean(accs):.4f}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
