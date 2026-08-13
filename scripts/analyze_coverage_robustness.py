#!/usr/bin/env python3
"""Does rim-centering win on clips where ball tracking fails?

    python3 scripts/analyze_coverage_robustness.py

Average test AUC hides this. The argument for rim-centering is robustness: the rim is a
large static object detected in ~94% of frames, while the ball is small and fast, so on
clips where tracking degrades a ball-centered crop points at the wrong place for much of
the clip and a rim crop is unaffected.

That predicts an **interaction**, not a main effect: ball-centered should fall off as ball
coverage drops, while rim-centered stays flat. This re-scores the trained checkpoints on
the frozen test set, split by the per-clip ball coverage recorded in
`data/processed/rim_arrivals.json`, and reports each arm within each coverage band.

If the interaction is there, rim-centering is worth pursuing for deployment even though it
loses on average. If both arms fall off together, the ball track is not the limiting
factor and the robustness argument does not hold on this data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from bed.evaluation.classification import roc_auc
from bed.training.train_vit_temporal import TemporalTransformerHead
from scripts.shot_outcome_campaign import ARMS, SPLIT_PATH, clip_id, load_arm, predict

WORK = Path("outputs/shot_outcome")
SEEDS = 5


def main() -> int:
    from bed.common.config import resolve_device

    device = torch.device(resolve_device(None))
    test_stems = json.loads(SPLIT_PATH.read_text())["test"]
    arrivals = {k.split("/")[1]: v for k, v in
                json.loads(Path("data/processed/rim_arrivals.json").read_text()).items()}

    coverage = np.array([arrivals.get(s, {}).get("ball_coverage", 1.0) for s in test_stems])
    bands = [("low  <0.90", coverage < 0.90),
             ("high >=0.90", coverage >= 0.90)]
    print(f"test clips: {len(test_stems)}   ball coverage: "
          f"p10 {np.percentile(coverage, 10):.2f} median {np.median(coverage):.2f}")
    for name, mask in bands:
        print(f"  {name}: {mask.sum()} clips")
    print()

    rows = {}
    for arm, (cache_dir, labels_file) in ARMS.items():
        if not cache_dir.exists():
            continue
        by_stem, label_by_stem = load_arm(cache_dir, labels_file)
        stems = [s for s in test_stems if s in by_stem]
        keep = np.array([s in by_stem for s in test_stems])
        x = np.stack([by_stem[s] for s in stems])
        y = np.array([label_by_stem[s] for s in stems])

        per_band = {name: [] for name, _ in bands}
        for seed in range(SEEDS):
            ckpt = WORK / arm / f"s{seed}" / "best_model.pt"
            if not ckpt.exists():
                continue
            state = torch.load(ckpt, map_location=device, weights_only=False)
            model = TemporalTransformerHead(feature_dim=x.shape[-1], num_layers=4, nhead=8,
                                            dropout=0.1, max_T=max(360, x.shape[1]))
            model.load_state_dict(state["model_state_dict"])
            model.to(device)
            probs = predict(model, x, device)
            for name, mask in bands:
                m = mask[keep]
                per_band[name].append(roc_auc(y[m], probs[m]))
        rows[arm] = {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in per_band.items() if v}

    print(f"{'arm':<16}" + "".join(f"{name:>20}" for name, _ in bands) + f"{'gap':>10}")
    for arm, band_scores in rows.items():
        cells = "".join(f"{band_scores[name][0]:>13.4f} +/-{band_scores[name][1]:.3f}"
                        for name, _ in bands if name in band_scores)
        if len(band_scores) == 2:
            gap = band_scores[bands[1][0]][0] - band_scores[bands[0][0]][0]
            cells += f"{gap:>+10.4f}"
        print(f"{arm:<16}{cells}")

    print("\nThe robustness claim predicts a LARGE positive gap for ball_centered "
          "(worse on low-coverage clips)\nand a near-zero gap for the rim arms. "
          "Similar gaps mean ball tracking is not the limiting factor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
